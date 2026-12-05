#!/usr/bin/env python3
"""Strict-load every inference checkpoint in the full organized project."""

import argparse
import csv
import hashlib
from pathlib import Path

import torch

from tc_gem.forward import FrozenForwardModel
from tc_gem.models import (
    ConditionalPriorVAE,
    ConditionalUNet1D,
    FMTC,
    LatentPropertySurrogate,
    TCGEM,
    build_generator,
)
from tc_gem.representation import CSCAE128DirectBowDecoder, CSCAE128Encoder


MODEL_CLASSES = {
    "tc_gem": TCGEM,
    "fm_tc": FMTC,
    "ddpm_tc": ConditionalUNet1D,
    "cvae_tc": ConditionalPriorVAE,
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args()
    inventory = list(
        csv.DictReader((args.root / "CHECKPOINTS.csv").open(encoding="utf-8"))
    )
    verified = 0
    for row in inventory:
        relative = Path(row["path"])
        path = args.root.parent / relative
        if path.stat().st_size != int(row["bytes"]):
            raise RuntimeError(f"size mismatch: {relative}")
        if not args.skip_checksums and sha256(path) != row["sha256"]:
            raise RuntimeError(f"checksum mismatch: {relative}")
        payload = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
        if "architecture" in payload:
            model = build_generator(payload["architecture"], payload.get("ablation", "full"))
        elif path.name == "encoder.pt":
            model = CSCAE128Encoder(**payload["model_config"])
        elif path.name == "decoder.pt":
            model = CSCAE128DirectBowDecoder(**payload["model_config"])
        elif path.name.startswith("surrogate_"):
            model = LatentPropertySurrogate()
        elif path.name == "forward_evaluator.pt":
            model = FrozenForwardModel()
        else:
            raise RuntimeError(f"unknown checkpoint role: {relative}")
        model.load_state_dict(payload["state_dict"], strict=True)
        verified += 1
    print(f"verified {verified} inference checkpoints")


if __name__ == "__main__":
    main()
