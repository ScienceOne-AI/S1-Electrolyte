from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tide_hms.data import PROPERTY_NAMES, load_formula_records, normalize_raw_record
from tide_hms.checkpoint import load_checkpoint
from tide_hms.metrics import compute_property_metrics, inverse_transform_tensor, load_transform_params
from tide_hms.training import _property_tensors


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a TIDE-family checkpoint.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--source-json", required=True)
    parser.add_argument("--target-transform-params", default="configs/target_transform_params.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--predictions-csv", default=None)
    parser.add_argument("--metrics-json", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    model, config, checkpoint = load_checkpoint(run_dir / "models.pt", device=args.device)
    transform_params = load_transform_params(args.target_transform_params)
    raw_records = load_formula_records(args.source_json)
    records = [normalize_raw_record(record, transform_params) for record in raw_records]
    selected = records
    with torch.no_grad():
        predictions = model(selected).cpu()
    targets, masks = _property_tensors(selected)
    original_predictions = inverse_transform_tensor(predictions, transform_params)
    original_targets = inverse_transform_tensor(targets, transform_params)
    metrics = compute_property_metrics(original_predictions, original_targets, masks)

    predictions_path = Path(args.predictions_csv or run_dir / "predictions.csv")
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["system", "temperature"] + [f"pred_{name}" for name in PROPERTY_NAMES] + [f"true_{name}" for name in PROPERTY_NAMES]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, record in enumerate(selected):
            row = {"system": record["system"], "temperature": record["temperature"]}
            row.update({f"pred_{name}": float(original_predictions[row_index, idx]) for idx, name in enumerate(PROPERTY_NAMES)})
            row.update({f"true_{name}": float(original_targets[row_index, idx]) for idx, name in enumerate(PROPERTY_NAMES)})
            writer.writerow(row)
    metrics_path = Path(args.metrics_json or run_dir / "prediction_metrics.json")
    metrics_path.write_text(json.dumps({"model_name": checkpoint["config"]["model_name"], "metrics": metrics}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
