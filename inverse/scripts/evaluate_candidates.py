#!/usr/bin/env python3
"""Compute Best@N, Top-10@N, and Mean@N from normalized properties."""

import argparse
import json
from pathlib import Path

from tc_gem.evaluation import aggregate_candidate_errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = aggregate_candidate_errors(payload["candidate_groups"], payload["targets"])
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
