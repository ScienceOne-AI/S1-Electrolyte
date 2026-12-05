from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="List the experiments declared for the TIDE paper.")
    parser.add_argument("--config", default=ROOT / "configs" / "experiments.json", type=Path)
    args = parser.parse_args()
    experiments = json.loads(args.config.read_text(encoding="utf-8"))
    print(json.dumps(experiments, indent=2))


if __name__ == "__main__":
    main()
