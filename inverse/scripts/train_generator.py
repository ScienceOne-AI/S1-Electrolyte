#!/usr/bin/env python3
"""Train one final inverse generator from a private preprocessed latent dataset."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler

from tc_gem.models import ABLATIONS, LatentPropertySurrogate, build_generator
from tc_gem.training import ExponentialMovingAverage, cvae_training_loss, ddpm_training_loss, flow_matching_loss


class LatentDataset(Dataset):
    def __init__(self, payload):
        self.payload = {key: torch.as_tensor(value) for key, value in payload.items()}
        lengths = {value.size(0) for value in self.payload.values()}
        if len(lengths) != 1:
            raise ValueError("all dataset tensors must have the same first dimension")

    def __len__(self):
        return next(iter(self.payload.values())).size(0)

    def __getitem__(self, index):
        return {key: value[index] for key, value in self.payload.items()}


def distributed_setup():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    return world_size, rank, local_rank


def build_model(method, ablation="full"):
    return build_generator(method, ablation)


def load_surrogate(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = LatentPropertySurrogate(**payload["model_config"])
    model.load_state_dict(payload.get("state_dict", payload.get("model_state_dict")))
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def batch_loss(method, model, batch, epoch, surrogate, property_weight, ablation="full"):
    latent = batch["latent"].float()
    if latent.ndim == 2:
        latent = latent.unsqueeze(1)
    condition = batch["condition"].float()
    if method in {"tc_gem", "fm_tc"}:
        return flow_matching_loss(
            model,
            latent,
            condition,
            surrogate=surrogate,
            raw_temperature_molality=batch.get("raw_tc"),
            raw_properties=batch.get("raw_properties"),
            property_weight=property_weight,
            condition_dropout=0.02,
            mixed_timesteps=method == "tc_gem" and ablation != "no_timestep",
        )["loss"]
    if method == "ddpm_tc":
        return ddpm_training_loss(model, latent, condition)
    return cvae_training_loss(model, latent, condition, epoch=epoch)["loss"]


@torch.no_grad()
def validate(method, model, loader, device, epoch, surrogate, property_weight, ablation="full"):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        size = batch["latent"].size(0)
        total += size * float(batch_loss(method, model, batch, epoch, surrogate, property_weight, ablation))
        count += size
    statistics = torch.tensor([total, count], device=device, dtype=torch.float64)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(statistics)
    # Every rank must use the same metric for scheduling and early stopping.
    return float(statistics[0] / statistics[1].clamp_min(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("tc_gem", "fm_tc", "ddpm_tc", "cvae_tc"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2, 42), required=True)
    parser.add_argument("--surrogate", type=Path)
    parser.add_argument("--property-weight", type=float)
    parser.add_argument("--benchmark", choices=("dense_id", "tc_ood"), default="tc_ood")
    parser.add_argument("--ablation", choices=ABLATIONS, default="full")
    args = parser.parse_args()
    if args.method != "tc_gem" and args.ablation != "full":
        parser.error("--ablation applies to TC-GEM only")
    endpoint = args.method == "tc_gem" and args.ablation != "no_endpoint"
    if endpoint and args.surrogate is None:
        parser.error("this TC-GEM variant requires --surrogate; use --ablation no_endpoint to disable it")
    if not endpoint and args.property_weight not in (None, 0.0):
        parser.error("the selected variant does not use endpoint property loss")
    if not endpoint:
        args.surrogate, args.property_weight = None, 0.0
    elif args.property_weight is None:
        args.property_weight = {"dense_id": 0.02260723045784652, "tc_ood": 0.02040313479745104}[args.benchmark]
    world_size, rank, local_rank = distributed_setup()
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dataset = LatentDataset(torch.load(args.dataset, map_location="cpu", weights_only=False))
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    split = round(0.9 * len(indices))
    train_set, valid_set = Subset(dataset, indices[:split]), Subset(dataset, indices[split:])
    global_batch = 1024 if args.method == "ddpm_tc" else 256
    if global_batch % world_size:
        raise ValueError("WORLD_SIZE must divide the configured global batch size")
    local_batch = max(1, global_batch // world_size)
    train_sampler = DistributedSampler(train_set, shuffle=True, seed=42) if world_size > 1 else None
    train_loader = DataLoader(train_set, batch_size=local_batch, shuffle=train_sampler is None, sampler=train_sampler)
    valid_loader = DataLoader(valid_set, batch_size=local_batch, shuffle=False)
    model = build_model(args.method, args.ablation).to(device)
    train_model = DistributedDataParallel(model, device_ids=[local_rank]) if world_size > 1 else model
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)
    ema = ExponentialMovingAverage(model, 0.999) if args.method in {"tc_gem", "fm_tc"} else None
    surrogate = load_surrogate(args.surrogate, device) if args.surrogate else None
    max_epochs = 400 if args.method == "cvae_tc" else 1000
    best, stale = float("inf"), 0
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, max_epochs + 1):
        if train_sampler:
            train_sampler.set_epoch(epoch)
        train_model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = batch_loss(args.method, train_model, batch, epoch, surrogate, args.property_weight, args.ablation)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema:
                ema.update(model)
        validation = validate(args.method, model, valid_loader, device, epoch, surrogate, args.property_weight, args.ablation)
        scheduler.step(validation)
        if validation < best - 1e-6:
            best, stale = validation, 0
            if rank == 0:
                payload = {
                    "architecture": args.method,
                    "ablation": args.ablation,
                    "benchmark": args.benchmark,
                    "train_seed": args.seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "loss": validation,
                }
                if ema:
                    payload["ema_model_state_dict"] = ema.state
                torch.save(payload, args.output / "best_model.pt")
        else:
            stale += 1
        if stale >= 80:
            break
    if world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
