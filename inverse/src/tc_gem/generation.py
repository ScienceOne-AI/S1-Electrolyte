"""Deterministic fixed-step Heun integration used for TC-GEM and FM-TC."""

from __future__ import annotations

import torch


@torch.no_grad()
def heun_sample(model, condition, *, num_candidates=50, steps=100, seed=0, device=None):
    if steps < 1:
        raise ValueError("steps must be positive")
    device = device or next(model.parameters()).device
    condition = condition.to(device)
    condition = condition.repeat_interleave(num_candidates, dim=0)
    generator = torch.Generator(device=device).manual_seed(seed)
    latent = torch.randn((condition.size(0), 1, 128), device=device, generator=generator)
    times = torch.linspace(0.0, 1.0, steps + 1, device=device)
    for index in range(steps):
        current = times[index].expand(latent.size(0))
        following = times[index + 1].expand(latent.size(0))
        delta = times[index + 1] - times[index]
        first = model(current, latent, condition)
        predicted = latent + delta * first
        second = model(following, predicted, condition)
        latent = latent + 0.5 * delta * (first + second)
    return latent
