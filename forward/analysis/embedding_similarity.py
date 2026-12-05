from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tide_hms.checkpoint import load_checkpoint
from tide_hms.data import load_formula_records, normalize_raw_record
from tide_hms.metrics import load_transform_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Export transport-sorted formula-embedding cosine similarities.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-json", required=True)
    parser.add_argument("--property", choices=("viscosity", "diffusion_coefficient", "conductivity"), default="conductivity")
    parser.add_argument("--target-transform-params", default="configs/target_transform_params.json")
    parser.add_argument("--output", default="results/embedding_similarity.csv")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    transforms = load_transform_params(args.target_transform_params)
    records = [normalize_raw_record(record, transforms) for record in load_formula_records(args.source_json)]
    records.sort(key=lambda record: float(record[args.property]))
    model, _, _ = load_checkpoint(args.checkpoint, args.device)
    with torch.no_grad():
        embeddings = F.normalize(model.encoder(records), dim=-1).cpu()
        similarities = embeddings @ embeddings.T
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "column", "cosine_similarity"])
        for row in range(similarities.shape[0]):
            for column in range(similarities.shape[1]):
                writer.writerow([row, column, float(similarities[row, column])])
    print(output)


if __name__ == "__main__":
    main()
