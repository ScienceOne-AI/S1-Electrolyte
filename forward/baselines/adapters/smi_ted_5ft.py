from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from rdkit import Chem
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.adapters.evaluation import inverse_transform_arrays, metric_values  # noqa: E402
from baselines.adapters.progress import write_progress  # noqa: E402
from baselines.adapters.smi_ted import (  # noqa: E402
    SmiTedEmbeddingModel,
    SmiTedTokenizer,
    load_embedding_model,
    sha256_file,
)
from formula_data import PROPERTY_NAMES, load_any_formula_records  # noqa: E402
from metrics import inverse_transform_value, load_transform_params  # noqa: E402
from baselines.protocol import DEFAULT_SPLIT_MANIFEST as PAPER_SPLIT_MANIFEST, paper_split  # noqa: E402


DEFAULT_SOURCE_JSON = ROOT / "baseline" / "bamboo" / "data" / "200data.json"
DEFAULT_TRANSFORM_PARAMS = ROOT / "data" / "preprocessed" / "target_transform_params.json"
DEFAULT_SPLIT_MANIFEST = PAPER_SPLIT_MANIFEST
DEFAULT_SMI_TED_DIR = ROOT / "baseline" / "IBM_SMI-TED-IC-main" / "smi_ted_light"
DEFAULT_CHECKPOINT = DEFAULT_SMI_TED_DIR / "smi-ted-Light1_40.pt"
DEFAULT_VOCAB = DEFAULT_SMI_TED_DIR / "bert_vocab_curated.txt"


@dataclass(frozen=True)
class FormulationComponent:
    smiles: str
    fraction: float
    kind: str


@dataclass(frozen=True)
class HeadConfig:
    input_dim: int = 769
    output_dim: int = len(PROPERTY_NAMES)
    dropout: float = 0.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end five-target SMI-TED fine-tuning with paper-style formulation sequences"
    )
    parser.add_argument("--source-json", type=Path, default=DEFAULT_SOURCE_JSON)
    parser.add_argument("--target-transform-params", type=Path, default=DEFAULT_TRANSFORM_PARAMS)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--vocab-file", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-components", type=int, default=6)
    parser.add_argument("--train-permutations", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=3)
    parser.add_argument("--head-warmup-epochs", type=int, default=10)
    parser.add_argument("--max-epochs", type=int, default=600)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    parser.add_argument("--encoder-learning-rate", type=float, default=3e-5)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--disable-permutation-augmentation", action="store_true")
    parser.add_argument("--allow-component-truncation", action="store_true")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def distributed_context(allow_cpu_fallback: bool) -> tuple[torch.device, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    elif allow_cpu_fallback:
        device = torch.device("cpu")
        backend = "gloo"
    else:
        raise RuntimeError("CUDA is required unless --allow-cpu-fallback is set")
    if world_size > 1:
        dist.init_process_group(backend=backend, init_method="env://")
    return device, rank, local_rank, world_size


def is_primary(rank: int) -> bool:
    return rank == 0


def barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def broadcast_metrics(values: Sequence[float], device: torch.device, world_size: int) -> list[float]:
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if world_size > 1:
        dist.broadcast(tensor, src=0)
    return [float(value) for value in tensor.cpu().tolist()]


def seed_everything(seed: int, rank: int) -> None:
    worker_seed = seed + rank
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(worker_seed)


def canonical_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(str(smiles or ""))
    if molecule is None:
        raise ValueError(f"Invalid component SMILES: {smiles}")
    return Chem.MolToSmiles(molecule, canonical=True)


def normalized_weights(items: Sequence[Mapping[str, object]], keys: Sequence[str]) -> list[float]:
    values = []
    for item in items:
        value = 0.0
        for key in keys:
            if item.get(key) is not None:
                value = float(item.get(key) or 0.0)
                break
        values.append(max(0.0, value))
    total = sum(values)
    if not values:
        return []
    if total <= 0.0:
        return [1.0 / len(values)] * len(values)
    return [value / total for value in values]


def merge_components(components: Sequence[FormulationComponent]) -> list[FormulationComponent]:
    merged: dict[tuple[str, str], float] = {}
    for component in components:
        key = (component.smiles, component.kind)
        merged[key] = merged.get(key, 0.0) + component.fraction
    total = sum(merged.values())
    if total <= 0.0:
        raise ValueError("A formulation has no positive component fractions")
    return [
        FormulationComponent(smiles=smiles, fraction=fraction / total, kind=kind)
        for (smiles, kind), fraction in merged.items()
        if fraction > 0.0
    ]


def build_components(raw: Mapping[str, object], normalized: Mapping[str, object]) -> list[FormulationComponent]:
    raw_salts = [item for item in (raw.get("salts") or []) if isinstance(item, Mapping)]
    raw_solvents = [item for item in (raw.get("solvents") or []) if isinstance(item, Mapping)]
    salt_weights = normalized_weights(raw_salts, ("salt_ratio", "molar_ratio"))
    solvent_weights = normalized_weights(raw_solvents, ("solv_ratio", "molar_ratio"))
    if raw_salts and raw_solvents:
        salt_fraction = min(1.0, max(0.0, float(normalized.get("bamboo_concentration", 0.0))))
    elif raw_salts:
        salt_fraction = 1.0
    else:
        salt_fraction = 0.0
    solvent_fraction = 1.0 - salt_fraction
    components = [
        FormulationComponent(
            smiles=canonical_smiles(str(item.get("smiles", ""))),
            fraction=salt_fraction * weight,
            kind="salt",
        )
        for item, weight in zip(raw_salts, salt_weights)
    ]
    components.extend(
        FormulationComponent(
            smiles=canonical_smiles(str(item.get("smiles", ""))),
            fraction=solvent_fraction * weight,
            kind="solvent",
        )
        for item, weight in zip(raw_solvents, solvent_weights)
    )
    return merge_components(components)


def canonical_order(components: Sequence[FormulationComponent]) -> list[FormulationComponent]:
    return sorted(components, key=lambda item: (0 if item.kind == "salt" else 1, -item.fraction, item.smiles))


def serialize_formulation(components: Sequence[FormulationComponent], max_components: int) -> str:
    fields = []
    for component in components:
        percentage = 100.0 * component.fraction
        fields.extend((component.smiles, f"{percentage:.6f}"))
    for _ in range(max_components - len(components)):
        fields.extend(("O", "0.0"))
    return "<sep>".join(fields) + "<sep>"


def load_split(
    split_manifest: Path,
    source_json: Path,
    normalized_records: Sequence[Mapping[str, object]],
    seed: int,
) -> tuple[dict[str, list[int]], dict]:
    split = paper_split(normalized_records, split_manifest)
    return split, {
        "seed": seed,
        "method": "shared_formula_manifest",
        "canonical_manifest": str(split_manifest.resolve()),
        "source_json": str(source_json.resolve()),
        "source_sha256": sha256_file(source_json),
        "sizes": {name: len(indices) for name, indices in split.items()},
    }


class FormulationDataset(Dataset):
    def __init__(
        self,
        indices: Sequence[int],
        components: Sequence[Sequence[FormulationComponent]],
        temperatures: np.ndarray,
        targets: np.ndarray,
        target_masks: np.ndarray,
        max_components: int,
        seed: int,
        permutations_per_sample: int,
        augment: bool,
    ) -> None:
        self.indices = list(indices)
        self.components = components
        self.temperatures = temperatures
        self.targets = targets
        self.target_masks = target_masks
        self.max_components = max_components
        self.seed = seed
        self.permutations_per_sample = max(1, permutations_per_sample if augment else 1)
        self.augment = augment
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.indices) * self.permutations_per_sample

    def __getitem__(self, virtual_index: int) -> tuple[int, str, float, np.ndarray, np.ndarray]:
        base_position = virtual_index // self.permutations_per_sample
        replica = virtual_index % self.permutations_per_sample
        record_index = self.indices[base_position]
        ordered = canonical_order(self.components[record_index])
        if self.augment and len(ordered) > 1:
            rng = random.Random(
                self.seed + self.epoch * 1_000_003 + record_index * 10_007 + replica * 101
            )
            ordered = list(ordered)
            rng.shuffle(ordered)
        sequence = serialize_formulation(ordered, self.max_components)
        return (
            record_index,
            sequence,
            float(self.temperatures[record_index]),
            self.targets[record_index],
            self.target_masks[record_index],
        )


def collate_batch(batch):
    indices, sequences, temperatures, targets, target_masks = zip(*batch)
    return (
        torch.tensor(indices, dtype=torch.long),
        list(sequences),
        torch.tensor(temperatures, dtype=torch.float32),
        torch.tensor(np.stack(targets), dtype=torch.float32),
        torch.tensor(np.stack(target_masks), dtype=torch.bool),
    )


class ResidualMultiTargetHead(nn.Module):
    def __init__(self, config: HeadConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.input_dim, config.input_dim)
        self.fc2 = nn.Linear(config.input_dim, config.input_dim)
        self.final = nn.Linear(config.input_dim, config.output_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = features + self.dropout(self.activation(self.fc1(features)))
        hidden = hidden + self.dropout(self.activation(self.fc2(hidden)))
        return self.final(hidden)


class SmiTedFiveTargetModel(nn.Module):
    def __init__(self, embedding_model: SmiTedEmbeddingModel, head_config: HeadConfig) -> None:
        super().__init__()
        self.embedding_model = embedding_model
        self.head = ResidualMultiTargetHead(head_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        temperatures: torch.Tensor,
        freeze_encoder: bool = False,
    ) -> torch.Tensor:
        if freeze_encoder:
            with torch.no_grad():
                embeddings = self.embedding_model(input_ids, attention_mask)
            embeddings = embeddings.detach()
        else:
            embeddings = self.embedding_model(input_ids, attention_mask)
        features = torch.cat((embeddings, temperatures.unsqueeze(1).to(embeddings.dtype)), dim=1)
        return self.head(features)


def masked_macro_mae(predictions: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    losses = []
    for target_index in range(targets.shape[1]):
        valid = masks[:, target_index]
        if torch.any(valid):
            losses.append(torch.abs(predictions[valid, target_index] - targets[valid, target_index]).mean())
    if not losses:
        raise ValueError("A batch contains no valid target labels")
    return torch.stack(losses).mean()


def precision_settings(precision: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    if device.type != "cuda" or precision == "fp32":
        return None, False
    if precision == "bf16" or (precision == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16, False
    return torch.float16, True


def make_loader(
    dataset: FormulationDataset,
    batch_size: int,
    num_workers: int,
    rank: int,
    world_size: int,
    shuffle: bool,
) -> tuple[DataLoader, DistributedSampler | None]:
    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            drop_last=False,
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        collate_fn=collate_batch,
    )
    return loader, sampler


def make_optimizer(
    model: SmiTedFiveTargetModel,
    args: argparse.Namespace,
    head_only: bool,
) -> torch.optim.Optimizer:
    if head_only:
        return torch.optim.AdamW(
            model.head.parameters(),
            lr=args.warmup_head_learning_rate,
            weight_decay=args.weight_decay,
        )
    return torch.optim.AdamW(
        [
            {
                "params": model.embedding_model.parameters(),
                "lr": args.encoder_learning_rate,
            },
            {
                "params": model.head.parameters(),
                "lr": args.head_learning_rate,
            },
        ],
        weight_decay=args.weight_decay,
    )


def train_epoch(
    model: DistributedDataParallel | SmiTedFiveTargetModel,
    raw_model: SmiTedFiveTargetModel,
    loader: DataLoader,
    tokenizer: SmiTedTokenizer,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    scaler: torch.cuda.amp.GradScaler | None,
    gradient_accumulation_steps: int,
    gradient_clip_norm: float,
    freeze_encoder: bool,
    world_size: int,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    batch_count = torch.zeros((), dtype=torch.float64, device=device)
    for batch_index, (_, sequences, temperatures, targets, target_masks) in enumerate(loader, start=1):
        input_ids, attention_mask = tokenizer.encode_batch(sequences, device)
        temperatures = temperatures.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        target_masks = target_masks.to(device, non_blocking=True)
        sync_step = batch_index % gradient_accumulation_steps == 0 or batch_index == len(loader)
        sync_context = model.no_sync() if isinstance(model, DistributedDataParallel) and not sync_step else None
        if sync_context is not None:
            sync_context.__enter__()
        try:
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                predictions = model(input_ids, attention_mask, temperatures, freeze_encoder)
                loss = masked_macro_mae(predictions.float(), targets, target_masks)
                scaled_loss = loss / gradient_accumulation_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        finally:
            if sync_context is not None:
                sync_context.__exit__(None, None, None)
        if sync_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), gradient_clip_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        loss_sum += loss.detach().double()
        batch_count += 1.0
    if world_size > 1:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(batch_count, op=dist.ReduceOp.SUM)
    return float((loss_sum / batch_count.clamp_min(1.0)).item())


@torch.no_grad()
def predict_indices(
    model: SmiTedFiveTargetModel,
    tokenizer: SmiTedTokenizer,
    components: Sequence[Sequence[FormulationComponent]],
    temperatures: np.ndarray,
    indices: Sequence[int],
    max_components: int,
    batch_size: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(indices), batch_size):
        batch_indices = list(indices[start : start + batch_size])
        sequences = [
            serialize_formulation(canonical_order(components[index]), max_components)
            for index in batch_indices
        ]
        input_ids, attention_mask = tokenizer.encode_batch(sequences, device)
        batch_temperatures = torch.tensor(
            temperatures[batch_indices], dtype=torch.float32, device=device
        )
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ):
            predictions = model(input_ids, attention_mask, batch_temperatures, False)
        outputs.append(predictions.float().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, len(PROPERTY_NAMES)))


def macro_r2_masked(
    predictions: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    transform_params: Mapping[str, Mapping[str, object]],
) -> float:
    original_predictions, original_targets = inverse_transform_arrays(
        predictions,
        targets,
        PROPERTY_NAMES,
        transform_params,
        inverse_transform_value,
    )
    values = []
    for target_index in range(len(PROPERTY_NAMES)):
        valid = masks[:, target_index]
        if np.count_nonzero(valid) >= 2:
            values.append(metric_values(
                original_predictions[valid, target_index], original_targets[valid, target_index]
            )["r2"])
    return float(np.nanmean(values)) if values else float("nan")


def transformed_macro_mae_masked(predictions: np.ndarray, targets: np.ndarray, masks: np.ndarray) -> float:
    values = []
    for target_index in range(targets.shape[1]):
        valid = masks[:, target_index]
        if np.any(valid):
            values.append(float(np.mean(np.abs(predictions[valid, target_index] - targets[valid, target_index]))))
    return float(np.mean(values)) if values else float("nan")


def build_evaluation(
    predictions: np.ndarray,
    targets: np.ndarray,
    target_masks: np.ndarray,
    split: Mapping[str, Sequence[int]],
    raw_records: Sequence[Mapping[str, object]],
    transform_params: Mapping[str, Mapping[str, object]],
) -> tuple[dict, pd.DataFrame]:
    original_predictions, original_targets = inverse_transform_arrays(
        predictions,
        targets,
        PROPERTY_NAMES,
        transform_params,
        inverse_transform_value,
    )
    rows = []
    metrics = {}
    for split_name, indices in split.items():
        split_metrics = {}
        index_array = np.asarray(indices, dtype=np.int64)
        for target_index, name in enumerate(PROPERTY_NAMES):
            valid = target_masks[index_array, target_index]
            valid_indices = index_array[valid]
            if len(valid_indices) >= 2:
                split_metrics[name] = metric_values(
                    original_predictions[valid_indices, target_index],
                    original_targets[valid_indices, target_index],
                )
            else:
                split_metrics[name] = {key: float("nan") for key in ("r2", "rmse", "mae", "mape")}
            split_metrics[name]["n"] = int(len(valid_indices))
            for record_index in valid_indices:
                rows.append(
                    {
                        "record_index": int(record_index),
                        "system": raw_records[record_index]["system"],
                        "temperature_K": float(raw_records[record_index]["temperature_K"]),
                        "split": split_name,
                        "target": name,
                        "true_transformed": float(targets[record_index, target_index]),
                        "pred_transformed": float(predictions[record_index, target_index]),
                        "true": float(original_targets[record_index, target_index]),
                        "pred": float(original_predictions[record_index, target_index]),
                    }
                )
        metrics[split_name] = split_metrics
    for split_name in ("val", "test"):
        metrics[f"{split_name}_macro"] = {
            metric_name: float(np.nanmean([
                values[metric_name] for values in metrics[split_name].values()
            ]))
            for metric_name in ("r2", "rmse", "mae", "mape")
        }
    return metrics, pd.DataFrame(rows)


def write_evaluation(
    output_dir: Path,
    tag: str,
    predictions: np.ndarray,
    targets: np.ndarray,
    target_masks: np.ndarray,
    split: Mapping[str, Sequence[int]],
    raw_records: Sequence[Mapping[str, object]],
    transform_params: Mapping[str, Mapping[str, object]],
    write_legacy_aliases: bool,
) -> dict:
    metrics, rows = build_evaluation(
        predictions, targets, target_masks, split, raw_records, transform_params
    )
    rows.to_csv(output_dir / f"predictions_{tag}.csv", index=False)
    (output_dir / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if write_legacy_aliases:
        rows.to_csv(output_dir / "predictions.csv", index=False)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def snapshot_state(model: SmiTedFiveTargetModel) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def save_checkpoint(
    path: Path,
    model_state: Mapping[str, torch.Tensor],
    checkpoint_type: str,
    epoch: int,
    val_macro_r2: float,
    val_macro_mae: float,
    metadata: Mapping[str, object],
) -> None:
    torch.save(
        {
            "model_state": dict(model_state),
            "checkpoint_type": checkpoint_type,
            "epoch": epoch,
            "val_macro_r2": val_macro_r2,
            "val_macro_mae_transformed": val_macro_mae,
            **metadata,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    device, rank, local_rank, world_size = distributed_context(args.allow_cpu_fallback)
    seed_everything(args.seed, rank)
    primary = is_primary(rank)
    if primary:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    barrier(world_size)

    raw_records = json.loads(args.source_json.read_text(encoding="utf-8"))
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError(f"Expected a non-empty JSON list in {args.source_json}")
    records = load_any_formula_records(args.source_json, args.target_transform_params)
    if len(raw_records) != len(records):
        raise ValueError("Raw and normalized record counts differ")
    split, split_metadata = load_split(
        args.split_manifest,
        args.source_json,
        records,
        args.seed,
    )
    transform_params = load_transform_params(args.target_transform_params)
    components = [build_components(raw, normalized) for raw, normalized in zip(raw_records, records)]
    truncated_records = []
    for record_index, formulation in enumerate(components):
        if len(formulation) > args.max_components:
            if not args.allow_component_truncation:
                raise ValueError(
                    f"Record {record_index} has {len(formulation)} components; "
                    "rerun with --allow-component-truncation to retain the largest fractions"
                )
            removed = sorted(formulation, key=lambda item: item.fraction, reverse=True)[args.max_components :]
            retained = sorted(formulation, key=lambda item: item.fraction, reverse=True)[: args.max_components]
            components[record_index] = merge_components(retained)
            truncated_records.append(
                {
                    "record_index": record_index,
                    "system": raw_records[record_index]["system"],
                    "original_count": len(formulation),
                    "removed": [asdict(item) for item in removed],
                }
            )

    targets = np.asarray(
        [[float(record[name]) for name in PROPERTY_NAMES] for record in records], dtype=np.float32
    )
    target_masks = np.asarray(
        [[bool(record.get(f"{name}_mask", True)) for name in PROPERTY_NAMES] for record in records],
        dtype=bool,
    )
    temperatures_c = np.asarray(
        [float(raw["temperature_K"]) - 273.15 for raw in raw_records], dtype=np.float32
    )
    train_temperatures = temperatures_c[np.asarray(split["train"], dtype=np.int64)]
    temperature_mean = float(train_temperatures.mean())
    temperature_std = float(train_temperatures.std())
    if temperature_std <= 1e-12:
        temperature_std = 1.0
    temperatures = (temperatures_c - temperature_mean) / temperature_std

    train_dataset = FormulationDataset(
        split["train"],
        components,
        temperatures,
        targets,
        target_masks,
        args.max_components,
        args.seed,
        1 if args.disable_permutation_augmentation else args.train_permutations,
        not args.disable_permutation_augmentation,
    )
    train_loader, train_sampler = make_loader(
        train_dataset,
        args.batch_size,
        args.num_workers,
        rank,
        world_size,
        True,
    )

    tokenizer = SmiTedTokenizer(args.vocab_file, max_len=202)
    embedding_model, encoder_config, checkpoint_metadata = load_embedding_model(
        args.checkpoint, len(tokenizer.tokens), device
    )
    raw_model = SmiTedFiveTargetModel(
        embedding_model,
        HeadConfig(input_dim=encoder_config.n_embd + 1, dropout=args.dropout),
    ).to(device)
    if world_size > 1:
        model: DistributedDataParallel | SmiTedFiveTargetModel = DistributedDataParallel(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
        )
    else:
        model = raw_model
    autocast_dtype, use_scaler = precision_settings(args.precision, device)
    scaler = torch.cuda.amp.GradScaler(enabled=True) if use_scaler else None

    max_epochs = min(args.max_epochs, 2) if args.smoke else args.max_epochs
    warmup_epochs = min(args.head_warmup_epochs, max_epochs)
    min_epochs = min(args.min_epochs, max_epochs)
    patience = min(args.early_stopping_patience, 2) if args.smoke else args.early_stopping_patience
    optimizer = make_optimizer(raw_model, args, head_only=warmup_epochs > 0)
    scheduler = None
    best_state = None
    best_epoch = 0
    val_r2_at_best_mae = float("nan")
    best_val_mae = float("inf")
    epochs_without_improvement = 0
    history = []
    stop_reason = "max_epochs"
    stop_epoch = max_epochs
    start_time = time.time()
    all_indices = list(range(len(records)))
    val_indices = split["val"]

    metadata = {}
    if primary:
        metadata = {
            "model_name": "SMI-TED-5FT",
            "base_checkpoint": str(args.checkpoint.resolve()),
            "base_checkpoint_sha256": sha256_file(args.checkpoint),
            "vocab_file": str(args.vocab_file.resolve()),
            "vocab_sha256": sha256_file(args.vocab_file),
            "source_json": str(args.source_json.resolve()),
            "source_sha256": sha256_file(args.source_json),
            "target_transform_params": str(args.target_transform_params.resolve()),
            "target_transform_sha256": sha256_file(args.target_transform_params),
            "split_manifest": str(args.split_manifest.resolve()) if args.split_manifest.exists() else None,
            "property_names": list(PROPERTY_NAMES),
            "temperature_unit": "celsius",
            "temperature_mean": temperature_mean,
            "temperature_std": temperature_std,
            "input_format": "paper_formulation_sequence_smiles_sep_molar_percent",
            "max_components": args.max_components,
            "train_permutations": train_dataset.permutations_per_sample,
            "encoder_config": asdict(encoder_config),
            "head_config": asdict(
                HeadConfig(input_dim=encoder_config.n_embd + 1, dropout=args.dropout)
            ),
            "checkpoint_metadata": checkpoint_metadata,
            "world_size": world_size,
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        }
        (args.output_dir / "split_manifest.json").write_text(
            json.dumps(split_metadata, indent=2), encoding="utf-8"
        )
        (args.output_dir / "data_metadata.json").write_text(
            json.dumps(
                {
                    **metadata,
                    "split_sizes": {name: len(indices) for name, indices in split.items()},
                    "missing_targets": {
                        name: int((~target_masks[:, index]).sum())
                        for index, name in enumerate(PROPERTY_NAMES)
                    },
                    "truncated_records": truncated_records,
                    "example_sequence": serialize_formulation(
                        canonical_order(components[0]), args.max_components
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        write_progress(
            args.output_dir,
            stage="head_warmup" if warmup_epochs > 0 else "fine_tuning",
            current=0,
            total=max_epochs,
            unit="epoch",
            message=f"DDP initialized with {world_size} process(es)",
            metrics={"effective_batch_size": args.batch_size * world_size * args.gradient_accumulation_steps},
        )

    for epoch in range(1, max_epochs + 1):
        head_only = epoch <= warmup_epochs
        if epoch == warmup_epochs + 1:
            optimizer = make_optimizer(raw_model, args, head_only=False)
            remaining_epochs = max(1, max_epochs - warmup_epochs)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining_epochs, eta_min=args.encoder_learning_rate * 0.1
            )
        train_dataset.set_epoch(epoch)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss = train_epoch(
            model,
            raw_model,
            train_loader,
            tokenizer,
            optimizer,
            device,
            autocast_dtype,
            scaler,
            args.gradient_accumulation_steps,
            args.gradient_clip_norm,
            head_only,
            world_size,
        )
        barrier(world_size)
        val_predictions = None
        if primary:
            val_predictions = predict_indices(
                raw_model,
                tokenizer,
                components,
                temperatures,
                val_indices,
                args.max_components,
                args.eval_batch_size,
                device,
                autocast_dtype,
            )
            val_targets = targets[np.asarray(val_indices, dtype=np.int64)]
            val_masks = target_masks[np.asarray(val_indices, dtype=np.int64)]
            val_macro_mae = transformed_macro_mae_masked(val_predictions, val_targets, val_masks)
            val_macro_r2 = macro_r2_masked(
                val_predictions, val_targets, val_masks, transform_params
            )
        else:
            val_macro_mae = 0.0
            val_macro_r2 = 0.0
        val_macro_mae, val_macro_r2 = broadcast_metrics(
            (val_macro_mae, val_macro_r2), device, world_size
        )
        if scheduler is not None:
            scheduler.step()

        improved = math.isfinite(val_macro_mae) and val_macro_mae < best_val_mae - 1e-10
        if improved:
            best_epoch = epoch
            val_r2_at_best_mae = val_macro_r2
            best_val_mae = val_macro_mae
            epochs_without_improvement = 0
            if primary:
                best_state = snapshot_state(raw_model)
        else:
            epochs_without_improvement += 1

        stage = "head_warmup" if head_only else "fine_tuning"
        row = {
            "epoch": epoch,
            "stage": stage,
            "train_macro_mae": train_loss,
            "val_macro_mae": val_macro_mae,
            "val_macro_r2": val_macro_r2,
            "best_epoch": best_epoch,
            "val_macro_r2_at_best_mae": val_r2_at_best_mae,
            "epochs_without_improvement": epochs_without_improvement,
            "elapsed_seconds": time.time() - start_time,
            "encoder_learning_rate": 0.0 if head_only else optimizer.param_groups[0]["lr"],
            "head_learning_rate": optimizer.param_groups[-1]["lr"],
        }
        if primary:
            history.append(row)
            write_progress(
                args.output_dir,
                stage=stage,
                current=epoch,
                total=max_epochs,
                unit="epoch",
                best_step=best_epoch or None,
                best_metric=best_val_mae if best_epoch else None,
                latest_metric=val_macro_mae,
                message=(
                    f"train_mae={train_loss:.6f} val_mae={val_macro_mae:.6f} "
                    f"val_macro_r2={val_macro_r2:.6f} patience={epochs_without_improvement}/{patience}"
                ),
                metrics=row,
            )
            if epoch == 1 or epoch % args.log_interval == 0:
                print(json.dumps(row), flush=True)

        barrier(world_size)
        should_stop = epoch >= min_epochs and epochs_without_improvement >= patience
        stop_flag = torch.tensor([1 if should_stop else 0], dtype=torch.int32, device=device)
        if world_size > 1:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            stop_reason = "early_stopping"
            stop_epoch = epoch
            break

    barrier(world_size)
    if primary:
        if best_state is None:
            best_state = snapshot_state(raw_model)
            best_epoch = stop_epoch
            val_r2_at_best_mae = val_macro_r2
            best_val_mae = val_macro_mae
        raw_model.load_state_dict(best_state)
        save_checkpoint(
            args.output_dir / "checkpoints" / "early_stop.pt",
            best_state,
            "early_stop_best_validation_macro_mae",
            best_epoch,
            val_r2_at_best_mae,
            best_val_mae,
            metadata,
        )
        all_predictions = predict_indices(
            raw_model,
            tokenizer,
            components,
            temperatures,
            all_indices,
            args.max_components,
            args.eval_batch_size,
            device,
            autocast_dtype,
        )
        metrics = write_evaluation(
            args.output_dir,
            "early_stop",
            all_predictions,
            targets,
            target_masks,
            split,
            raw_records,
            transform_params,
            True,
        )
        pd.DataFrame(history).to_csv(args.output_dir / "history.csv", index=False)
        summary = {
            "model": "SMI-TED-5FT",
            "best_epoch": best_epoch,
            "val_macro_r2_at_best_mae": val_r2_at_best_mae,
            "best_val_macro_mae_transformed": best_val_mae,
            "stop_epoch": stop_epoch,
            "stop_reason": stop_reason,
            "test_macro": metrics["test_macro"],
            "elapsed_seconds": time.time() - start_time,
            "world_size": world_size,
        }
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_progress(
            args.output_dir,
            stage="completed",
            current=stop_epoch,
            total=stop_epoch,
            unit="epoch",
            best_step=best_epoch,
            best_metric=best_val_mae,
            latest_metric=best_val_mae,
            message=f"completed with {stop_reason}",
            metrics=summary,
        )
        print(json.dumps(summary, indent=2), flush=True)
    barrier(world_size)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
