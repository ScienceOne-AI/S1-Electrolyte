"""Condition and property transforms frozen for each reported benchmark."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from .constants import CONDITION_FIELDS


def load_params(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def transform(values: torch.Tensor, spec: dict) -> torch.Tensor:
    kind = spec.get("type", spec.get("transform", "zscore"))
    if kind in {"linear", "zscore"}:
        base = values
    elif kind in {"log", "log_zscore"}:
        base = values.clamp_min(1e-10).log()
    elif kind == "log10_zscore":
        base = values.clamp_min(1e-30).log10()
    elif kind == "log1p_zscore":
        base = values.clamp_min(-1 + 1e-10).log1p()
    else:
        raise ValueError(f"unknown transform: {kind}")
    mean = spec.get("mean", spec.get("log_mean"))
    std = spec.get("std", spec.get("log_std"))
    return (base - float(mean)) / float(std)


def normalize_condition(records: list[dict], params: dict) -> torch.Tensor:
    columns = []
    for name in CONDITION_FIELDS:
        values = torch.tensor([float(record[name]) for record in records])
        columns.append(transform(values, params[name]) if name in params else values)
    return torch.stack(columns, dim=1)
