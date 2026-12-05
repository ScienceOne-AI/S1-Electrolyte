#!/usr/bin/env python3
"""Regenerate the frozen corpus design when the private anchor input is available."""

import argparse
import json
from pathlib import Path

from tc_gem.data import build_corpus


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--solvents", type=Path, default=Path("vocab/solvents.json"))
    parser.add_argument("--salts", type=Path, default=Path("vocab/salts.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records, counts = build_corpus(
        load(args.solvents), load(args.salts), private_anchors=load(args.anchors)
    )
    args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"records": len(records), "construction_counts": counts}, indent=2))


if __name__ == "__main__":
    main()
