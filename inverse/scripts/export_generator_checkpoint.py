#!/usr/bin/env python3
"""Export a training checkpoint as a compact inference-only state."""

import argparse
from pathlib import Path

import torch
from tc_gem.models import ABLATIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--method", choices=("tc_gem", "fm_tc", "ddpm_tc", "cvae_tc"), required=True
    )
    parser.add_argument("--benchmark", choices=("dense_id", "tc_ood"), required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2, 42), required=True)
    parser.add_argument("--ablation", choices=ABLATIONS)
    args = parser.parse_args()
    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    if args.method in {"tc_gem", "fm_tc"} and "ema_model_state_dict" in payload:
        state = payload["ema_model_state_dict"]
    else:
        state = payload.get("model_state_dict", payload.get("state_dict"))
    if state is None:
        raise KeyError("checkpoint has no model state")
    state = {key.removeprefix("module."): value.detach().cpu() for key, value in state.items()}
    output = {
        "state_dict": state,
        "architecture": args.method,
        "benchmark": args.benchmark,
        "train_seed": args.seed,
        "ablation": args.ablation or payload.get("ablation", "full"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
