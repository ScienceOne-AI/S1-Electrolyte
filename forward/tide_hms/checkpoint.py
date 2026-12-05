from __future__ import annotations

from pathlib import Path

import torch

from .model import PropertyRegressor
from .training import TrainingConfig, _build_backbone


def config_from_checkpoint(payload: dict) -> TrainingConfig:
    return TrainingConfig(
        n_frames=int(payload.get("n_frames", 100)),
        hidden_dim=int(payload.get("hidden_dim", 256)),
        gnn_hidden_dim=int(payload.get("gnn_hidden_dim", 128)),
        gnn_layers=int(payload.get("gnn_layers", 3)),
        gnn_dropout=float(payload.get("gnn_dropout", 0.1)),
        aggregation_heads=int(payload.get("aggregation_heads", payload.get("formula_aggregation_heads", 4))),
        aggregation_layers=int(payload.get("aggregation_layers", payload.get("formula_aggregation_layers", 1))),
        aggregation_dropout=float(payload.get("aggregation_dropout", payload.get("formula_aggregation_dropout", 0.1))),
        batch_size=int(payload.get("batch_size", 32)),
        pretrain_epochs=int(payload.get("pretrain_epochs", payload.get("epochs_pretrain", 600))),
        finetune_epochs=int(payload.get("finetune_epochs", payload.get("epochs_finetune", 600))),
        learning_rate=float(payload.get("learning_rate", payload.get("lr", 1e-4))),
        weight_decay=float(payload.get("weight_decay", 1e-4)),
        seed=int(payload.get("seed", 42)),
        method=str(payload.get("method", "tide_hms")),
        backbone=str(payload.get("backbone", "gnn_sa")),
    )


def build_model(config: TrainingConfig, device: str | torch.device = "cpu") -> PropertyRegressor:
    encoder = _build_backbone(config)
    return PropertyRegressor(encoder, config.hidden_dim).to(device)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if set(checkpoint) != {"config", "model_state_dict"}:
        raise ValueError("Expected a native TIDE checkpoint with config and model_state_dict fields")
    if not isinstance(checkpoint["model_state_dict"], dict):
        raise ValueError("Checkpoint field model_state_dict must be a state dict")
    config = config_from_checkpoint(checkpoint["config"])
    config.device = str(device)
    model = build_model(config, device=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, config, checkpoint
