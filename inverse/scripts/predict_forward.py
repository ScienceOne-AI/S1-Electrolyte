#!/usr/bin/env python3
"""Run the frozen benchmark evaluator on formulation records."""

import argparse
import json
from pathlib import Path

from tc_gem.forward import load_forward_evaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/forward_evaluator.pt"))
    parser.add_argument("--transforms", type=Path, default=Path("configs/models/forward_transforms.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = json.loads(args.input.read_text(encoding="utf-8"))
    result = load_forward_evaluator(
        args.checkpoint, args.transforms, args.device
    ).predict_records(records)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
