from __future__ import annotations

import argparse
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tide_hms.checkpoint import load_checkpoint
from tide_hms.data import PROPERTY_NAMES, load_formula_records, normalize_raw_record
from tide_hms.metrics import inverse_transform_tensor, load_transform_params


def values(specification: str) -> list[float]:
    start, stop, count = specification.split(":")
    return torch.linspace(float(start), float(stop), int(count)).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a formula over a temperature-concentration grid.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--formula-json", required=True, help="JSON list; the first formula is scanned")
    parser.add_argument("--target-transform-params", default="configs/target_transform_params.json")
    parser.add_argument("--temperatures", default="253.15:353.15:21", help="start:stop:count in kelvin")
    parser.add_argument("--concentrations", default="0.1:2.0:20", help="start:stop:count in mol/kg")
    parser.add_argument("--output", default="results/continuous_conditions.csv")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    raw = load_formula_records(args.formula_json)[0]
    grid = []
    for temperature in values(args.temperatures):
        for concentration in values(args.concentrations):
            record = deepcopy(raw)
            record["temperature_K"] = temperature
            record["temperature"] = temperature
            record["salt_molar_ratio"] = concentration
            grid.append(record)
    transforms = load_transform_params(args.target_transform_params)
    records = [normalize_raw_record(record, transforms) for record in grid]
    model, _, checkpoint = load_checkpoint(args.checkpoint, args.device)
    with torch.no_grad():
        predictions = inverse_transform_tensor(model(records).cpu(), transforms)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        fields = ["temperature_K", "salt_concentration"] + list(PROPERTY_NAMES)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record, prediction in zip(grid, predictions):
            row = {"temperature_K": record["temperature_K"], "salt_concentration": record["salt_molar_ratio"]}
            row.update({name: float(prediction[index]) for index, name in enumerate(PROPERTY_NAMES)})
            writer.writerow(row)
    print(json.dumps({"model": checkpoint["config"]["model_name"], "rows": len(grid), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
