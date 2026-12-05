#!/usr/bin/env python3
"""Label formulation-condition records with the frozen forward evaluator."""

import argparse
import json
from pathlib import Path

from tc_gem.forward import PROPERTY_NAMES, load_forward_evaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/forward_evaluator.pt"))
    parser.add_argument("--transforms", type=Path, default=Path("configs/models/forward_transforms.json"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    records = json.loads(args.input.read_text(encoding="utf-8"))
    evaluator = load_forward_evaluator(args.checkpoint, args.transforms, args.device)
    outputs = evaluator.predict_records(records)
    for record, prediction in zip(records, outputs):
        record.update(prediction["raw"])
        record.update(
            {
                f"{key}_normalized": prediction["normalized"][key]
                for key in PROPERTY_NAMES
            }
        )
    args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
