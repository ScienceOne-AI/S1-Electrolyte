from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .data import (
    PROPERTY_NAMES,
    fit_target_transform_params,
    load_formula_records,
    normalize_raw_record,
    save_target_transform_params,
    split_indices_from_manifest,
)
from .model import (
    FormulaFeaturizer,
    HMS_TARGETS,
    HierarchicalRecordFormulaBackbone,
    HierarchicalTrajectoryPretrainer,
    PropertyRegressor,
    set_aligned_hard_freeze,
)
from .trajectory import compute_multi_scale_targets, load_cached_case, load_cached_targets
from .backbones import GroupedFormulaBackbone, PAPER_BACKBONES, StaticFormulaBackbone


SUPPORTED_METHODS = ("none", "tide", "tide_hms")


@dataclass
class TrainingConfig:
    source_json: str = "data/raw/formula_data.json"
    traj_root: str = "data/traj"
    cache_root: str = "data/cache"
    output_dir: str = "outputs/tide_hms"
    split_manifest: str = "data/splits/formula_split_seed42.json"
    n_frames: int = 100
    hidden_dim: int = 256
    gnn_hidden_dim: int = 128
    gnn_layers: int = 3
    gnn_dropout: float = 0.1
    aggregation_heads: int = 4
    aggregation_layers: int = 1
    aggregation_dropout: float = 0.1
    batch_size: int = 32
    pretrain_epochs: int = 600
    finetune_epochs: int = 600
    finetune_early_stopping_patience: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    validation_interval: int = 10
    trajectory_temperature_tolerance: float = 0.5
    seed: int = 42
    device: str = "cuda:0"
    method: str = "tide_hms"
    excluded_targets: tuple[str, ...] = ()
    backbone: str = "gnn_sa"


def public_model_config(cfg: TrainingConfig) -> dict:
    architectures = {
        "morgan_ws": "morgan_weighted_sum",
        "morgan_sa": "morgan_self_attention_weighted_sum",
        "gnn_ws": "gnn_weighted_sum",
        "gnn_sa": "gnn_self_attention_weighted_sum",
    }
    return {
        "model_name": {"none": "No pretraining", "tide": "TIDE", "tide_hms": "TIDE-HMS"}[cfg.method],
        "formula_architecture": (
            "hierarchical_multiscale_gnn"
            if cfg.method == "tide_hms" and cfg.backbone == "gnn_sa"
            else architectures[cfg.backbone]
        ),
        "backbone": cfg.backbone,
        "method": cfg.method,
        "property_names": list(PROPERTY_NAMES),
        "n_frames": int(cfg.n_frames),
        "hidden_dim": int(cfg.hidden_dim),
        "gnn_hidden_dim": int(cfg.gnn_hidden_dim),
        "gnn_layers": int(cfg.gnn_layers),
        "gnn_dropout": float(cfg.gnn_dropout),
        "formula_aggregation_heads": int(cfg.aggregation_heads),
        "formula_aggregation_layers": int(cfg.aggregation_layers),
        "formula_aggregation_dropout": float(cfg.aggregation_dropout),
    }


def _record_key(record: Mapping[str, object]) -> tuple[str, float]:
    return str(record["system"]), float(record["temperature"])


def _parse_case_name(name: str) -> tuple[str, float] | None:
    match = re.match(r"^(case_\d+)_([0-9.]+)K(?:_.+)?$", name)
    return (match.group(1), float(match.group(2))) if match else None


def _index_cases(root: str | Path, cache_name: str | None = None) -> dict[str, list[tuple[float, str]]]:
    indexed: dict[str, list[tuple[float, str]]] = {}
    root = Path(root)
    if not root.exists():
        return indexed
    for path in root.iterdir():
        parsed = _parse_case_name(path.name)
        if not path.is_dir() or parsed is None or (cache_name is not None and not (path / cache_name).exists()):
            continue
        indexed.setdefault(parsed[0], []).append((parsed[1], path.name))
    return indexed


def match_records_to_cases(records: Sequence[dict], cfg: TrainingConfig) -> tuple[list[dict], list[str]]:
    raw_index = _index_cases(cfg.traj_root)
    cache_name = f"traj_cache_{cfg.n_frames}f.npz"
    cache_index = _index_cases(cfg.cache_root, cache_name=cache_name)
    selected_records: list[dict] = []
    case_names: list[str] = []
    for record in records:
        system, temperature = _record_key(record)
        candidates = raw_index.get(system, []) or cache_index.get(system, [])
        if not candidates:
            continue
        closest_temperature, case_name = min(candidates, key=lambda item: abs(item[0] - temperature))
        if abs(closest_temperature - temperature) > cfg.trajectory_temperature_tolerance:
            continue
        if not (Path(cfg.cache_root) / case_name / cache_name).exists():
            continue
        selected_records.append(record)
        case_names.append(case_name)
    if not selected_records:
        raise ValueError("No formula records have matching trajectory caches")
    return selected_records, case_names


def _split_indices(records: Sequence[dict], cfg: TrainingConfig) -> tuple[list[int], list[int], list[int]]:
    return split_indices_from_manifest(records, cfg.split_manifest)


def _load_trajectory_targets(case_names: Sequence[str], cfg: TrainingConfig) -> dict[str, torch.Tensor]:
    rows = []
    for case_name in case_names:
        path = Path(cfg.cache_root) / case_name / f"traj_cache_{cfg.n_frames}f.npz"
        try:
            targets = load_cached_targets(path)
        except ValueError:
            targets = compute_multi_scale_targets(load_cached_case(path))
        rows.append({name: targets[name][: cfg.n_frames] for name in HMS_TARGETS})
    return {name: torch.stack([row[name] for row in rows], dim=0).float() for name in HMS_TARGETS}


def _standardize_trajectory_targets(targets: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized = {}
    for name, values in targets.items():
        normalized[name] = (values - values.mean(dim=0, keepdim=True)) / values.std(
            dim=0, keepdim=True, unbiased=False
        ).clamp_min(1e-6)
    return normalized


def _training_trajectory_subset(
    records: Sequence[dict],
    case_names: Sequence[str],
    train_indices: Sequence[int],
) -> tuple[list[dict], list[str]]:
    return (
        [records[index] for index in train_indices],
        [case_names[index] for index in train_indices],
    )


def _property_tensors(records: Sequence[Mapping[str, object]]) -> tuple[torch.Tensor, torch.Tensor]:
    targets = torch.tensor([[float(record[name]) for name in PROPERTY_NAMES] for record in records], dtype=torch.float32)
    masks = torch.tensor([[bool(record.get(f"{name}_mask", True)) for name in PROPERTY_NAMES] for record in records], dtype=torch.bool)
    return targets, masks


def _batches(indices: Sequence[int], batch_size: int, shuffle: bool, seed: int):
    values = torch.tensor(list(indices), dtype=torch.long)
    if shuffle and values.numel() > 1:
        values = values[torch.randperm(values.numel(), generator=torch.Generator().manual_seed(seed))]
    for start in range(0, values.numel(), batch_size):
        yield values[start : start + batch_size]


def _select_records(records: Sequence[dict], indices: torch.Tensor) -> list[dict]:
    return [records[int(index)] for index in indices.tolist()]


def _masked_mse(predictions: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    squared = (predictions - targets).square() * masks.to(predictions.dtype)
    return squared.sum() / masks.sum().clamp_min(1)


def _build_backbone(cfg: TrainingConfig) -> HierarchicalRecordFormulaBackbone:
    if cfg.backbone not in PAPER_BACKBONES:
        raise ValueError(f"Unsupported backbone {cfg.backbone!r}; choose from {PAPER_BACKBONES}")
    if cfg.method != "tide_hms":
        return GroupedFormulaBackbone(
            backbone=cfg.backbone,
            hidden_dim=cfg.hidden_dim,
            molecular_dim=cfg.gnn_hidden_dim,
            gnn_layers=cfg.gnn_layers,
            gnn_dropout=cfg.gnn_dropout,
            attention_heads=cfg.aggregation_heads,
            attention_layers=cfg.aggregation_layers,
            attention_dropout=cfg.aggregation_dropout,
        )
    if cfg.backbone != "gnn_sa":
        return StaticFormulaBackbone(
            backbone=cfg.backbone,
            hidden_dim=cfg.hidden_dim,
            molecular_dim=cfg.gnn_hidden_dim,
            gnn_layers=cfg.gnn_layers,
            dropout=cfg.gnn_dropout,
            attention_heads=cfg.aggregation_heads,
        )
    formula_featurizer = FormulaFeaturizer(
        gnn_hidden_dim=cfg.gnn_hidden_dim,
        gnn_layers=cfg.gnn_layers,
        gnn_dropout=cfg.gnn_dropout,
        aggregation_heads=cfg.aggregation_heads,
        aggregation_layers=cfg.aggregation_layers,
        aggregation_dropout=cfg.aggregation_dropout,
    )
    return HierarchicalRecordFormulaBackbone(formula_featurizer, hidden_dim=cfg.hidden_dim)


def pretrain(
    records: Sequence[dict],
    targets: Mapping[str, torch.Tensor],
    cfg: TrainingConfig,
) -> tuple[HierarchicalRecordFormulaBackbone, list[dict]]:
    if cfg.method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {cfg.method!r}; choose from {SUPPORTED_METHODS}")
    if cfg.method == "tide_hms" and cfg.backbone not in {"gnn_sa", "morgan_sa"}:
        raise ValueError("The paper evaluates TIDE-HMS only with gnn_sa and morgan_sa")
    unknown_targets = set(cfg.excluded_targets) - set(HMS_TARGETS)
    if unknown_targets:
        raise ValueError(f"Unknown excluded trajectory targets: {sorted(unknown_targets)}")
    active_targets = tuple(name for name in HMS_TARGETS if name not in cfg.excluded_targets)
    if cfg.method == "tide_hms" and cfg.backbone == "morgan_sa":
        active_targets = tuple(name for name in active_targets if name in {"molecule", "formula"})
    if not active_targets:
        raise ValueError("At least one trajectory target must remain active")
    if cfg.method == "none" or cfg.pretrain_epochs == 0:
        return _build_backbone(cfg), []
    device = torch.device(cfg.device)
    model = HierarchicalTrajectoryPretrainer(
        _build_backbone(cfg),
        cfg.hidden_dim,
        {name: int(targets[name].shape[-1]) for name in HMS_TARGETS},
        cfg.n_frames,
        routing="shared" if cfg.method == "tide" else "aligned",
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    weights = {name: 1.0 / len(active_targets) for name in active_targets}
    history: list[dict] = []
    for epoch in tqdm(range(1, cfg.pretrain_epochs + 1), desc=f"{cfg.method} pretrain"):
        model.train()
        train_total = 0.0
        seen = 0
        for batch_indices in _batches(range(len(records)), cfg.batch_size, True, cfg.seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            batch_records = _select_records(records, batch_indices)
            requires_grad = {parameter: parameter.requires_grad for parameter in model.parameters()}
            batch_loss = 0.0
            try:
                for target_name in active_targets:
                    if cfg.method == "tide_hms":
                        set_aligned_hard_freeze(model, target_name)
                    prediction = model.forward_target(batch_records, target_name)
                    target = targets[target_name][batch_indices].to(device)
                    loss = F.huber_loss(prediction, target) * weights[target_name]
                    loss.backward()
                    batch_loss += float(loss.detach().cpu())
            finally:
                for parameter, state in requires_grad.items():
                    parameter.requires_grad_(state)
            optimizer.step()
            train_total += batch_loss * int(batch_indices.numel())
            seen += int(batch_indices.numel())
        row = {"epoch": epoch, "train_loss": train_total / max(seen, 1)}
        history.append(row)
    return model.backbone, history


def finetune(
    backbone: HierarchicalRecordFormulaBackbone,
    records: Sequence[dict],
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    cfg: TrainingConfig,
) -> tuple[PropertyRegressor, list[dict]]:
    device = torch.device(cfg.device)
    model = PropertyRegressor(backbone, cfg.hidden_dim).to(device)
    targets, masks = _property_tensors(records)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history: list[dict] = []
    best_state = None
    best_val_loss = float("inf")
    best_val_epoch = 0
    epochs_without_improvement = 0
    for epoch in tqdm(range(1, cfg.finetune_epochs + 1), desc=f"{cfg.method} finetune"):
        model.train()
        total = 0.0
        seen = 0
        for batch_indices in _batches(train_indices, cfg.batch_size, True, cfg.seed + 10000 + epoch):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(_select_records(records, batch_indices))
            loss = _masked_mse(prediction, targets[batch_indices].to(device), masks[batch_indices].to(device))
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * int(batch_indices.numel())
            seen += int(batch_indices.numel())
        row = {"epoch": epoch, "train_loss": total / max(seen, 1)}
        if val_indices and (epoch % cfg.validation_interval == 0 or epoch == cfg.finetune_epochs):
            model.eval()
            index = torch.tensor(val_indices, dtype=torch.long)
            with torch.no_grad():
                prediction = model(_select_records(records, index))
                val_loss = _masked_mse(prediction, targets[index].to(device), masks[index].to(device))
            row["val_loss"] = float(val_loss.cpu())
            if row["val_loss"] < best_val_loss:
                best_val_loss = row["val_loss"]
                best_val_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += cfg.validation_interval
            row["best_val_epoch"] = best_val_epoch
            row["best_val_loss"] = best_val_loss
        history.append(row)
        if (
            val_indices
            and cfg.finetune_early_stopping_patience > 0
            and epochs_without_improvement >= cfg.finetune_early_stopping_patience
        ):
            row["stop_reason"] = "early_stopping"
            row["early_stopping_patience"] = cfg.finetune_early_stopping_patience
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def run_training(cfg: TrainingConfig) -> dict:
    torch.manual_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_records = load_formula_records(cfg.source_json)
    untransformed = [normalize_raw_record(record) for record in raw_records]
    selected_untransformed, case_names = match_records_to_cases(untransformed, cfg)
    train_indices, val_indices, test_indices = _split_indices(selected_untransformed, cfg)
    selected_keys = {_record_key(record) for record in selected_untransformed}
    selected_raw = [record for record in raw_records if (str(record["system"]), float(record["temperature_K"])) in selected_keys]
    train_keys = {_record_key(selected_untransformed[index]) for index in train_indices}
    train_raw = [
        record
        for record in selected_raw
        if (str(record["system"]), float(record["temperature_K"])) in train_keys
    ]
    transform_params = fit_target_transform_params(train_raw)
    transform_path = output_dir / "target_transform_params.json"
    save_target_transform_params(transform_path, transform_params)
    normalized_by_key = {
        (str(record["system"]), float(record["temperature_K"])): normalize_raw_record(record, transform_params)
        for record in selected_raw
    }
    records = [normalized_by_key[_record_key(record)] for record in selected_untransformed]
    pretrain_records, train_case_names = _training_trajectory_subset(records, case_names, train_indices)
    trajectory_targets = _standardize_trajectory_targets(_load_trajectory_targets(train_case_names, cfg))
    backbone, pretrain_history = pretrain(pretrain_records, trajectory_targets, cfg)
    model, finetune_history = finetune(backbone, records, train_indices, val_indices, cfg)
    checkpoint = {"config": public_model_config(cfg), "model_state_dict": model.state_dict()}
    torch.save(checkpoint, output_dir / "models.pt")
    metrics_payload = {
        "model_name": public_model_config(cfg)["model_name"],
        "config": asdict(cfg),
        "case_names": case_names,
        "split_indices": {"train": train_indices, "val": val_indices, "test": test_indices},
        "pretrain_history": pretrain_history,
        "finetune_history": finetune_history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return checkpoint
