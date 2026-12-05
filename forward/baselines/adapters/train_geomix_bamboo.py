from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from baselines.protocol import DEFAULT_SPLIT_MANIFEST, EARLY_STOPPING_PATIENCE, MAX_EPOCHS, VALIDATION_INTERVAL, paper_split
from tide_hms.data import (
    PROPERTY_NAMES,
    fit_target_transform_params,
    load_formula_records,
    normalize_raw_record,
    save_target_transform_params,
)
from tide_hms.metrics import compute_property_metrics, inverse_transform_tensor
from tide_hms.model import MLP

from .bamboo import BambooFormulaFeaturizer
from .geomix import GeoMixFormulaFeaturizer


class FivePropertyModel(nn.Module):
    def __init__(self, featurizer: nn.Module, output_dim: int):
        super().__init__()
        self.featurizer = featurizer
        self.head = MLP(int(featurizer.output_dim), 256, output_dim)

    def forward(self, records):
        return self.head(self.featurizer(records))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the GeoMix or Bamboo five-property TIDE baseline adapter.")
    parser.add_argument("--baseline", choices=("geomix", "bamboo"), required=True)
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--geomix-root", type=Path)
    parser.add_argument("--bamboo-checkpoint-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--early-stopping-patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--validation-interval", type=int, default=VALIDATION_INTERVAL)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    return parser.parse_args()


def batches(indices: list[int], batch_size: int, shuffle: bool, seed: int):
    values = torch.tensor(indices, dtype=torch.long)
    if shuffle:
        values = values[torch.randperm(len(values), generator=torch.Generator().manual_seed(seed))]
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size].tolist()


def target_tensors(records: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    targets = torch.tensor([[float(record[name]) for name in PROPERTY_NAMES] for record in records])
    masks = torch.tensor([[bool(record.get(f"{name}_mask", True)) for name in PROPERTY_NAMES] for record in records])
    return targets, masks


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    error = (prediction - target).square() * mask.to(prediction.dtype)
    return error.sum() / mask.sum().clamp_min(1)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    raw_records = load_formula_records(args.source_json)
    split = paper_split(raw_records, args.split_manifest)
    transform_params = fit_target_transform_params([raw_records[index] for index in split["train"]])
    records = [normalize_raw_record(record, transform_params) for record in raw_records]
    targets, masks = target_tensors(records)

    if args.baseline == "geomix":
        featurizer = GeoMixFormulaFeaturizer(geomix_root=args.geomix_root)
    else:
        if args.bamboo_checkpoint_dir is None:
            raise ValueError("--bamboo-checkpoint-dir is required for the Bamboo baseline")
        featurizer = BambooFormulaFeaturizer(ckpt_dir=args.bamboo_checkpoint_dir)
    model = FivePropertyModel(featurizer, len(PROPERTY_NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for indices in batches(split["train"], args.batch_size, True, args.seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            prediction = model([records[index] for index in indices])
            loss = masked_mse(prediction, targets[indices].to(device), masks[indices].to(device))
            loss.backward()
            optimizer.step()
            train_total += float(loss.detach().cpu()) * len(indices)
            train_count += len(indices)
        row = {"epoch": epoch, "train_loss": train_total / max(train_count, 1)}
        if epoch % args.validation_interval == 0 or epoch == args.max_epochs:
            model.eval()
            with torch.no_grad():
                prediction = model([records[index] for index in split["val"]])
                val_loss = masked_mse(
                    prediction,
                    targets[split["val"]].to(device),
                    masks[split["val"]].to(device),
                )
            row["val_loss"] = float(val_loss.cpu())
            if row["val_loss"] < best_val_loss:
                best_val_loss = row["val_loss"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += args.validation_interval
        history.append(row)
        if epochs_without_improvement >= args.early_stopping_patience:
            break

    if best_state is None:
        raise RuntimeError("No validation checkpoint was produced")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_prediction = model([records[index] for index in split["test"]]).cpu()
    original_prediction = inverse_transform_tensor(test_prediction, transform_params)
    original_target = inverse_transform_tensor(targets[split["test"]], transform_params)
    metrics = compute_property_metrics(original_prediction, original_target, masks[split["test"]])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"baseline": args.baseline, "state_dict": best_state, "best_epoch": best_epoch},
        args.output_dir / "models.pt",
    )
    save_target_transform_params(args.output_dir / "target_transform_params.json", transform_params)
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"baseline": args.baseline, "best_epoch": best_epoch, "metrics": metrics, "history": history}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
