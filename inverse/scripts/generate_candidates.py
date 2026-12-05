#!/usr/bin/env python3
"""Generate and decode candidates from any reported model family."""

import argparse
import json
from pathlib import Path

import torch

from tc_gem.generation import heun_sample
from tc_gem.models import ConditionalPriorVAE, ConditionalUNet1D, FMTC, TCGEM, ddpm_sample, build_generator
from tc_gem.representation import CSCAE128DirectBowDecoder


MODELS = {
    "tc_gem": TCGEM,
    "fm_tc": FMTC,
    "ddpm_tc": ConditionalUNet1D,
    "cvae_tc": ConditionalPriorVAE,
}


@torch.no_grad()
def sample(model, method, queries, candidates, seed, device):
    if method in {"tc_gem", "fm_tc"}:
        return heun_sample(
            model, queries, num_candidates=candidates, steps=100, seed=seed, device=device
        )
    if method == "ddpm_tc":
        return ddpm_sample(
            model, queries, num_candidates=candidates, steps=1000, seed=seed, device=device
        )
    condition = queries.to(device).repeat_interleave(candidates, dim=0)
    generator = torch.Generator(device=device).manual_seed(seed)
    return model.sample_prior(condition, generator=generator).reshape(-1, 1, 128)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("queries", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, default=Path("checkpoints/decoder.pt"))
    parser.add_argument("--method", choices=tuple(MODELS), help="Needed for legacy checkpoints")
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = torch.load(args.model, map_location="cpu", weights_only=False)
    method = args.method or payload.get("architecture")
    if method not in MODELS:
        raise ValueError("provide --method for a checkpoint without architecture metadata")
    model = build_generator(method, payload.get("ablation", "full")).to(args.device).eval()
    model.load_state_dict(payload.get("state_dict", payload), strict=True)
    decoder_payload = torch.load(args.decoder, map_location="cpu", weights_only=False)
    decoder = CSCAE128DirectBowDecoder(solvent_input_mode="none").to(args.device).eval()
    decoder.load_state_dict(decoder_payload.get("state_dict", decoder_payload), strict=True)
    queries = torch.tensor(json.loads(args.queries.read_text()), dtype=torch.float32)
    latents = sample(model, method, queries, args.candidates, args.seed, args.device)
    decoded = decoder.predict(latents[:, 0])
    shape = (queries.size(0), args.candidates)
    result = {
        "method": method,
        "latent": latents.reshape(*shape, 128).cpu().tolist(),
        "bow": decoded["bow_vec"].reshape(*shape, 76).cpu().tolist(),
        "solvent_count": decoded["solvent_count"].reshape(*shape).cpu().tolist(),
        "salt_index": decoded["salt_index"].reshape(*shape).cpu().tolist(),
    }
    args.output.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
