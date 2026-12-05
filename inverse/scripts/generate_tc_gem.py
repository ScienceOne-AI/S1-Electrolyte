#!/usr/bin/env python3
"""Generate and decode TC-GEM candidates from normalized seven-field queries."""

import argparse
import json
from pathlib import Path

import torch

from tc_gem.generation import heun_sample
from tc_gem.models import TCGEM
from tc_gem.representation import CSCAE128DirectBowDecoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("queries", type=Path, help="JSON array of normalized seven-value queries")
    parser.add_argument("--model", type=Path, default=Path("checkpoints/models/tc_ood/tc_gem_seed2.pt"))
    parser.add_argument("--decoder", type=Path, default=Path("checkpoints/decoder.pt"))
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_payload = torch.load(args.model, map_location="cpu", weights_only=False)
    model = TCGEM()
    model.load_state_dict(model_payload.get("state_dict", model_payload), strict=True)
    model.to(args.device).eval()
    decoder_payload = torch.load(args.decoder, map_location="cpu", weights_only=False)
    decoder = CSCAE128DirectBowDecoder(solvent_input_mode="none")
    decoder.load_state_dict(
        decoder_payload.get("state_dict", decoder_payload), strict=True
    )
    decoder.to(args.device).eval()
    queries = torch.tensor(
        json.loads(args.queries.read_text(encoding="utf-8")), dtype=torch.float32
    )
    latents = heun_sample(
        model,
        queries,
        num_candidates=args.candidates,
        steps=args.steps,
        seed=args.seed,
        device=args.device,
    )
    with torch.no_grad():
        decoded = decoder.predict(latents[:, 0])
    query_count = queries.size(0)
    result = {
        "benchmark": model_payload.get("benchmark", "tc_ood"),
        "train_seed": model_payload.get("train_seed", 2),
        "latent": latents.reshape(query_count, args.candidates, 128).cpu().tolist(),
        "bow": decoded["bow_vec"].reshape(query_count, args.candidates, 76).cpu().tolist(),
        "solvent_count": decoded["solvent_count"].reshape(query_count, args.candidates).cpu().tolist(),
        "salt_index": decoded["salt_index"].reshape(query_count, args.candidates).cpu().tolist(),
    }
    args.output.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
