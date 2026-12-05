#!/usr/bin/env python3
"""Train the frozen endpoint surrogate on Dense-ID or center-only T/C-OOD data."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from tc_gem.models import LatentPropertySurrogate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    payload = torch.load(args.dataset, map_location="cpu", weights_only=False)
    latent = torch.as_tensor(payload["latent"]).reshape(-1, 128).float()
    tc = torch.as_tensor(payload["raw_tc"]).reshape(-1, 2).float()
    properties = torch.as_tensor(payload["raw_properties"]).reshape(-1, 5).float()
    permutation = torch.randperm(len(latent), generator=torch.Generator().manual_seed(2026072107))
    validation_size = round(0.1 * len(latent))
    validation_indices, train_indices = permutation[:validation_size], permutation[validation_size:]
    transformed = LatentPropertySurrogate.transform_properties(properties[train_indices])
    config = {
        "latent_dim": 128,
        "tc_dim": 2,
        "output_dim": 5,
        "width": 384,
        "depth": 4,
        "expansion": 2,
        "dropout": 0.05,
        "tc_mean": tc[train_indices].mean(0).tolist(),
        "tc_std": tc[train_indices].std(0, unbiased=False).clamp_min(1e-8).tolist(),
        "property_mean": transformed.mean(0).tolist(),
        "property_std": transformed.std(0, unbiased=False).clamp_min(1e-8).tolist(),
    }
    device = torch.device(args.device)
    model = LatentPropertySurrogate(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)
    train_loader = DataLoader(TensorDataset(latent[train_indices], tc[train_indices], properties[train_indices]), batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(2026072108))
    validation_loader = DataLoader(TensorDataset(latent[validation_indices], tc[validation_indices], properties[validation_indices]), batch_size=args.batch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    best, stale = float("inf"), 0
    for epoch in range(1, 301):
        model.train()
        for batch_latent, batch_tc, batch_properties in train_loader:
            batch_latent, batch_tc, batch_properties = (item.to(device) for item in (batch_latent, batch_tc, batch_properties))
            loss = F.smooth_l1_loss(model(batch_latent, batch_tc), model.normalize_properties(batch_properties), beta=0.5)
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        model.eval(); losses = []
        with torch.no_grad():
            for batch_latent, batch_tc, batch_properties in validation_loader:
                batch_latent, batch_tc, batch_properties = (item.to(device) for item in (batch_latent, batch_tc, batch_properties))
                losses.append(float(F.smooth_l1_loss(model(batch_latent, batch_tc), model.normalize_properties(batch_properties), beta=0.5)))
        validation = sum(losses) / len(losses); scheduler.step(validation)
        if validation < best - 1e-6:
            best, stale = validation, 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": config, "epoch": epoch, "val_loss": validation}, args.output / "best_model.pt")
        else: stale += 1
        if stale >= 30: break


if __name__ == "__main__":
    main()
