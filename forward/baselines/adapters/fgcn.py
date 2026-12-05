from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.rdmolops import GetAdjacencyMatrix
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from formula_data import PROPERTY_NAMES, load_any_formula_records  # noqa: E402
from metrics import inverse_transform_value, load_transform_params  # noqa: E402
from baselines.adapters.evaluation import macro_r2_from_transformed, write_evaluation_bundle  # noqa: E402
from baselines.adapters.progress import write_progress  # noqa: E402
from baselines.protocol import DEFAULT_SPLIT_MANIFEST, paper_split  # noqa: E402


DEFAULT_SOURCE_JSON = ROOT / "data" / "raw" / "formula_data.json"
DEFAULT_TRANSFORM_PARAMS = ROOT / "configs" / "target_transform_params.json"
ELECTRONEGATIVITY = {
    "H": 2.20,
    "Li": 0.98,
    "B": 2.04,
    "C": 2.55,
    "N": 3.04,
    "O": 3.44,
    "F": 3.98,
    "P": 2.19,
    "S": 2.58,
    "Cl": 3.16,
}


@dataclass(frozen=True)
class ModelConfig:
    node_dim: int = 100
    component_slots: int = 4
    graph_layers: int = 4
    hidden_dim_1: int = 200
    hidden_dim_2: int = 100
    output_dim: int = len(PROPERTY_NAMES)


@dataclass
class DenseGraph:
    nodes: torch.Tensor
    adjacency: torch.Tensor


@dataclass
class FGCNSample:
    record_index: int
    component_graphs: list[DenseGraph]
    component_weights: torch.Tensor
    temperature: torch.Tensor
    targets: torch.Tensor


class FGCNDataset(Dataset):
    def __init__(self, samples: Sequence[FGCNSample], indices: Sequence[int]):
        self.samples = samples
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> FGCNSample:
        return self.samples[self.indices[index]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch reproduction of IBM FGCN_optimized for TIDE")
    parser.add_argument("--source-json", type=Path, default=DEFAULT_SOURCE_JSON)
    parser.add_argument("--target-transform-params", type=Path, default=DEFAULT_TRANSFORM_PARAMS)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=600)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scheduler-patience", type=int, default=20)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--init-upstream-gcn", type=Path)
    parser.add_argument("--freeze-upstream-gcn", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def smiles_to_dense_graph(smiles: str, node_dim: int = 100) -> DenseGraph:
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")
    molecule.UpdatePropertyCache(strict=False)
    molecule = Chem.AddHs(molecule)
    nodes = np.zeros((molecule.GetNumAtoms(), node_dim), dtype=np.float32)
    for atom in molecule.GetAtoms():
        atomic_number = atom.GetAtomicNum()
        if 1 <= atomic_number <= node_dim:
            nodes[atom.GetIdx(), atomic_number - 1] = ELECTRONEGATIVITY.get(atom.GetSymbol(), 0.0)
    adjacency = GetAdjacencyMatrix(molecule, useBO=True).astype(np.float32)
    adjacency += np.eye(molecule.GetNumAtoms(), dtype=np.float32)
    return DenseGraph(nodes=torch.from_numpy(nodes), adjacency=torch.from_numpy(adjacency))


def empty_graph(node_dim: int = 100) -> DenseGraph:
    return DenseGraph(nodes=torch.zeros((1, node_dim), dtype=torch.float32), adjacency=torch.ones((1, 1)))


def fit_temperature_transform(records: Sequence[dict], train_indices: Sequence[int]) -> tuple[float, float]:
    values = np.asarray([float(record["temperature"]) for record in records], dtype=np.float32)
    train_values = values[np.asarray(train_indices, dtype=np.int64)]
    mean = float(train_values.mean())
    scale = float(train_values.std())
    return mean, scale if scale > 1e-12 else 1.0


def normalized_component_fractions(components: Sequence[dict]) -> np.ndarray:
    fractions = np.asarray(
        [float(component.get("molar_ratio", 0.0)) for component in components], dtype=np.float32
    )
    if not np.isfinite(fractions).all() or float(fractions.sum()) <= 0.0:
        fractions = np.ones(len(components), dtype=np.float32)
    return fractions / fractions.sum()


def component_weights(record: dict, max_solvents: int, max_salts: int) -> np.ndarray:
    solvents = list(record.get("solvents", []))
    salts = list(record.get("salts", []))
    solvent_fractions = normalized_component_fractions(solvents)
    salt_fractions = normalized_component_fractions(salts)
    salt_fraction = float(np.clip(record.get("bamboo_concentration", 0.0), 0.0, 1.0))
    weights = np.zeros(max_solvents + max_salts, dtype=np.float32)
    weights[: len(solvents)] = solvent_fractions * (1.0 - salt_fraction)
    weights[max_solvents : max_solvents + len(salts)] = salt_fractions * salt_fraction
    total = float(weights.sum())
    return weights / total if total > 0.0 else weights


def build_samples(
    records: Sequence[dict],
    temperature_mean: float,
    temperature_scale: float,
    max_solvents: int,
    max_salts: int,
) -> tuple[list[FGCNSample], dict[str, DenseGraph]]:
    unique_smiles = sorted(
        {
            str(component["smiles"])
            for record in records
            for component in [*record.get("solvents", []), *record.get("salts", [])]
        }
    )
    graph_cache = {smiles: smiles_to_dense_graph(smiles) for smiles in unique_smiles}
    samples = []
    for index, record in enumerate(records):
        solvents = list(record.get("solvents", []))
        salts = list(record.get("salts", []))
        if not solvents or not salts:
            raise ValueError(f"Record {index} must contain at least one solvent and one salt")
        graphs = [graph_cache[str(component["smiles"])] for component in solvents]
        graphs.extend(empty_graph() for _ in range(max_solvents - len(solvents)))
        graphs.extend(graph_cache[str(component["smiles"])] for component in salts)
        graphs.extend(empty_graph() for _ in range(max_salts - len(salts)))
        samples.append(
            FGCNSample(
                record_index=index,
                component_graphs=graphs,
                component_weights=torch.tensor(
                    component_weights(record, max_solvents, max_salts), dtype=torch.float32
                ),
                temperature=torch.tensor(
                    [(float(record["temperature"]) - temperature_mean) / temperature_scale],
                    dtype=torch.float32,
                ),
                targets=torch.tensor([float(record[name]) for name in PROPERTY_NAMES], dtype=torch.float32),
            )
        )
    return samples, graph_cache


class FGCNEncoder(nn.Module):
    def __init__(self, node_dim: int, graph_layers: int):
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.empty(node_dim, node_dim)) for _ in range(graph_layers)]
        )
        for weight in self.weights:
            nn.init.xavier_uniform_(weight)

    def forward(self, graph: DenseGraph, device: torch.device) -> torch.Tensor:
        nodes = graph.nodes.to(device)
        adjacency = graph.adjacency.to(device)
        degree = adjacency.sum(dim=-1).clamp_min(1e-12)
        for weight in self.weights:
            nodes = torch.tanh(((adjacency @ nodes) / degree.unsqueeze(1)) @ weight)
        return nodes.mean(dim=0)


class TIDEFGCN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.component_encoders = nn.ModuleList(
            [FGCNEncoder(config.node_dim, config.graph_layers) for _ in range(config.component_slots)]
        )
        self.regressor = nn.Sequential(
            nn.Linear(config.component_slots * config.node_dim + 1, config.hidden_dim_1),
            nn.Sigmoid(),
            nn.Linear(config.hidden_dim_1, config.hidden_dim_2),
            nn.Sigmoid(),
            nn.Linear(config.hidden_dim_2, config.output_dim),
        )

    def forward(self, sample: FGCNSample, device: torch.device) -> torch.Tensor:
        weights = sample.component_weights.to(device)
        weighted_embeddings = [
            encoder(graph, device) * weights[index]
            for index, (encoder, graph) in enumerate(zip(self.component_encoders, sample.component_graphs))
        ]
        formulation = torch.cat([*weighted_embeddings, sample.temperature.to(device)])
        return self.regressor(formulation)


def collate_samples(batch: Sequence[FGCNSample]) -> list[FGCNSample]:
    return list(batch)


def resolve_device(requested: str, allow_cpu_fallback: bool) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if not allow_cpu_fallback:
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        return torch.device("cpu")
    return torch.device(requested)


def forward_batch(model: TIDEFGCN, samples: Sequence[FGCNSample], device: torch.device) -> torch.Tensor:
    return torch.stack([model(sample, device) for sample in samples], dim=0)


def train_epoch(
    model: TIDEFGCN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for samples in loader:
        optimizer.zero_grad(set_to_none=True)
        predictions = forward_batch(model, samples, device)
        targets = torch.stack([sample.targets for sample in samples]).to(device)
        loss = nn.functional.mse_loss(predictions, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * len(samples)
        total_samples += len(samples)
    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate_with_predictions(
    model: TIDEFGCN, loader: DataLoader, device: torch.device
) -> tuple[float, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    outputs = []
    for samples in loader:
        predictions = forward_batch(model, samples, device)
        targets = torch.stack([sample.targets for sample in samples]).to(device)
        loss = nn.functional.mse_loss(predictions, targets)
        total_loss += float(loss) * len(samples)
        total_samples += len(samples)
        outputs.append(predictions.cpu().numpy())
    return total_loss / max(1, total_samples), np.concatenate(outputs, axis=0).astype(np.float64)


@torch.no_grad()
def predict_all(model: TIDEFGCN, samples: Sequence[FGCNSample], device: torch.device) -> np.ndarray:
    model.eval()
    return np.stack([model(sample, device).cpu().numpy() for sample in samples]).astype(np.float64)


@torch.no_grad()
def predict_indices(
    model: TIDEFGCN,
    samples: Sequence[FGCNSample],
    indices: Sequence[int],
    device: torch.device,
) -> np.ndarray:
    model.eval()
    return np.stack([model(samples[index], device).cpu().numpy() for index in indices]).astype(np.float64)


def metric_values(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    residual = predictions - targets
    mse = float(np.mean(np.square(residual)))
    denominator = float(np.sum(np.square(targets - targets.mean())))
    return {
        "r2": float(1.0 - np.sum(np.square(residual)) / denominator) if denominator > 0.0 else float("nan"),
        "rmse": float(math.sqrt(mse)),
        "mae": float(np.mean(np.abs(residual))),
        "mape": float(np.mean(np.abs(residual) / np.maximum(np.abs(targets), 1e-12)) * 100.0),
    }


def load_upstream_gcn(model: TIDEFGCN, checkpoint_path: Path, freeze: bool) -> dict:
    payload = np.load(checkpoint_path)
    layer_keys = [f"layer_{index}" for index in range(model.config.graph_layers)]
    missing = [key for key in layer_keys if key not in payload]
    if missing:
        raise KeyError(f"Missing converted F-GCN layers: {missing}")
    for encoder in model.component_encoders:
        for index, parameter in enumerate(encoder.weights):
            converted = torch.tensor(payload[f"layer_{index}"], dtype=parameter.dtype)
            if converted.shape != parameter.shape:
                raise ValueError(
                    f"Layer {index} shape mismatch: converted={tuple(converted.shape)} model={tuple(parameter.shape)}"
                )
            parameter.data.copy_(converted)
            parameter.requires_grad_(not freeze)
    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "sha256": sha256_file(checkpoint_path),
        "layers": layer_keys,
        "replicated_to_component_slots": model.config.component_slots,
        "frozen": freeze,
    }


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = resolve_device(args.device, args.allow_cpu_fallback)

    records = load_any_formula_records(args.source_json, args.target_transform_params)
    raw_records = json.loads(args.source_json.read_text(encoding="utf-8"))
    transform_params = load_transform_params(args.target_transform_params)
    transformed_targets = np.asarray(
        [[float(record[name]) for name in PROPERTY_NAMES] for record in records], dtype=np.float64
    )
    split = paper_split(records, args.split_manifest)
    split_by_index = {index: name for name, indices in split.items() for index in indices}
    temperature_mean, temperature_scale = fit_temperature_transform(records, split["train"])
    max_solvents = max(len(record.get("solvents", [])) for record in records)
    max_salts = max(len(record.get("salts", [])) for record in records)
    samples, graph_cache = build_samples(
        records,
        temperature_mean,
        temperature_scale,
        max_solvents,
        max_salts,
    )
    split_manifest = {
        "seed": args.seed,
        "method": "shared_formula_manifest",
        "canonical_manifest": str(args.split_manifest.resolve()),
        "source_json": str(args.source_json.resolve()),
        "source_sha256": sha256_file(args.source_json),
        "sizes": {name: len(indices) for name, indices in split.items()},
        "records": [
            {
                "record_index": index,
                "system": str(raw_records[index]["system"]),
                "temperature_K": float(raw_records[index]["temperature_K"]),
                "split": split_by_index[index],
            }
            for index in range(len(records))
        ],
    }
    (args.output_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    component_weight_matrix = np.stack([sample.component_weights.numpy() for sample in samples])
    data_metadata = {
        "n_records": len(records),
        "n_unique_molecules": len(graph_cache),
        "node_feature_dim": 100,
        "component_slots": [
            *[f"solvent_{index + 1}" for index in range(max_solvents)],
            *[f"salt_{index + 1}" for index in range(max_salts)],
        ],
        "max_solvents": max_solvents,
        "max_salts": max_salts,
        "component_weight_source": "solvent molar ratios combined with formula_data.bamboo_concentration",
        "component_weight_min": component_weight_matrix.min(axis=0).tolist(),
        "component_weight_max": component_weight_matrix.max(axis=0).tolist(),
        "temperature_mean_K": temperature_mean,
        "temperature_scale_K": temperature_scale,
        "property_names": list(PROPERTY_NAMES),
    }
    (args.output_dir / "data_metadata.json").write_text(json.dumps(data_metadata, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(json.dumps({"output_dir": str(args.output_dir), "status": "prepared", **data_metadata}, indent=2))
        return

    model_config = ModelConfig(component_slots=max_solvents + max_salts)
    model = TIDEFGCN(model_config).to(device)
    upstream_load = None
    if args.init_upstream_gcn is not None:
        upstream_load = load_upstream_gcn(model, args.init_upstream_gcn, args.freeze_upstream_gcn)
    train_loader = DataLoader(
        FGCNDataset(samples, split["train"]),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=args.num_workers,
        collate_fn=collate_samples,
    )
    val_loader = DataLoader(
        FGCNDataset(samples, split["val"]),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_samples,
    )
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=args.scheduler_factor, patience=args.scheduler_patience
    )
    max_epochs = min(args.max_epochs, 3) if args.smoke else args.max_epochs
    patience = min(args.early_stopping_patience, 2) if args.smoke else args.early_stopping_patience
    min_epochs = min(args.min_epochs, max_epochs)
    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    start_time = time.time()
    stop_reason = "max_epochs"
    stop_epoch = max_epochs
    write_progress(
        args.output_dir,
        stage="training",
        current=0,
        total=max_epochs,
        unit="epoch",
        message="training initialized",
    )
    for epoch in range(1, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_predictions = evaluate_with_predictions(model, val_loader, device)
        val_targets = transformed_targets[np.asarray(split["val"], dtype=np.int64)]
        val_macro_r2 = macro_r2_from_transformed(
            val_predictions,
            val_targets,
            PROPERTY_NAMES,
            transform_params,
            inverse_transform_value,
        )
        scheduler.step(val_loss)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_r2": val_macro_r2,
                "learning_rate": learning_rate,
            }
        )
        if val_loss < best_val_loss - 1e-10:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epoch == 1 or epoch % args.log_interval == 0 or epoch == max_epochs:
            print(
                f"epoch={epoch} train_loss={train_loss:.8f} val_loss={val_loss:.8f} "
                f"val_macro_r2={val_macro_r2:.8f} best_epoch={best_epoch} lr={learning_rate:.6g}",
                flush=True,
            )
            write_progress(
                args.output_dir,
                stage="training",
                current=epoch,
                total=max_epochs,
                unit="epoch",
                best_step=best_epoch,
                best_metric=best_val_loss,
                latest_metric=val_macro_r2,
                message=f"train_loss={train_loss:.8g} val_loss={val_loss:.8g} lr={learning_rate:.6g}",
                metrics={"train_loss": train_loss, "val_loss": val_loss, "val_macro_r2": val_macro_r2},
            )
        if epoch >= min_epochs and epochs_without_improvement >= patience:
            stop_reason = "early_stopping_patience"
            stop_epoch = epoch
            break
    write_progress(
        args.output_dir,
        stage="finalizing",
        current=stop_epoch,
        total=max_epochs,
        unit="epoch",
        best_step=best_epoch,
        best_metric=best_val_loss,
        latest_metric=history[-1]["val_macro_r2"],
        message=stop_reason,
    )
    if best_state is None:
        raise RuntimeError("F-GCN training did not produce a checkpoint")
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_common = {
        "model_config": asdict(model_config),
        "temperature_mean": temperature_mean,
        "temperature_scale": temperature_scale,
        "property_names": list(PROPERTY_NAMES),
        "seed": args.seed,
        "source_sha256": split_manifest["source_sha256"],
        "upstream_gcn_load": upstream_load,
    }
    model.load_state_dict(best_state)
    transformed_predictions = predict_all(model, samples, device)
    metrics = write_evaluation_bundle(
        args.output_dir,
        "early_stop",
        transformed_predictions,
        transformed_targets,
        split,
        PROPERTY_NAMES,
        raw_records,
        transform_params,
        inverse_transform_value,
        write_legacy_aliases=True,
    )
    pd.DataFrame(history).to_csv(args.output_dir / "history.csv", index=False)
    checkpoint = {
        **checkpoint_common,
        "model_state": best_state,
        "checkpoint_type": "early_stop_best_val_loss",
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stop_epoch": stop_epoch,
        "stop_reason": stop_reason,
    }
    torch.save(checkpoint, checkpoint_dir / "early_stop.pt")
    torch.save(checkpoint, args.output_dir / "best_model.pt")
    run_config = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "resolved_device": str(device),
        "model_config": asdict(model_config),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "stop_epoch": stop_epoch,
        "stop_reason": stop_reason,
        "elapsed_seconds": time.time() - start_time,
        "upstream_gcn_load": upstream_load,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    write_progress(
        args.output_dir,
        stage="completed",
        current=stop_epoch,
        total=stop_epoch,
        unit="epoch",
        best_step=best_epoch,
        best_metric=best_val_loss,
        latest_metric=history[-1]["val_macro_r2"],
        message=stop_reason,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "stop_epoch": stop_epoch,
                "stop_reason": stop_reason,
                "test_macro": metrics["test_macro"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
