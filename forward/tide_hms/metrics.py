from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import torch

from .data import PROPERTY_NAMES


def load_transform_params(path: str | Path | None) -> dict:
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def inverse_transform_value(name: str, value: float, transform_params: Mapping[str, Mapping[str, object]] | None) -> float:
    if not transform_params or name not in transform_params:
        return float(value)
    params = transform_params[name]
    base = float(value) * float(params["std"]) + float(params["mean"])
    kind = params.get("type")
    if kind == "log1p_zscore":
        return math.expm1(base)
    if kind == "log_zscore":
        return math.exp(base)
    if kind == "log10_zscore":
        return 10.0**base
    return base


def inverse_transform_tensor(
    values: torch.Tensor,
    transform_params: Mapping[str, Mapping[str, object]] | None,
    property_names: Sequence[str] = PROPERTY_NAMES,
) -> torch.Tensor:
    columns = []
    for idx, name in enumerate(property_names):
        column = [inverse_transform_value(name, float(value), transform_params) for value in values[:, idx].detach().cpu()]
        columns.append(torch.tensor(column, dtype=torch.float32))
    return torch.stack(columns, dim=1)


def compute_property_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    property_names: Sequence[str] = PROPERTY_NAMES,
) -> dict:
    metrics = {}
    for idx, name in enumerate(property_names):
        mask = masks[:, idx].bool()
        if mask.sum() == 0:
            continue
        p = preds[mask, idx]
        y = targets[mask, idx]
        mse = torch.mean((p - y) ** 2)
        mae = torch.mean(torch.abs(p - y))
        mape = torch.mean(torch.abs((p - y) / y.abs().clamp_min(1e-12))) * 100.0
        var = torch.sum((y - y.mean()) ** 2)
        residual = torch.sum((p - y) ** 2)
        r2 = 1.0 - residual / var
        metrics[name] = {
            "rmse": float(torch.sqrt(mse)),
            "mae": float(mae),
            "mape": float(mape),
            "r2": float(r2),
        }
    return metrics


def flatten_metrics(metrics: Mapping[str, Mapping[str, float]], suffix: str = "") -> dict:
    return {
        f"{name}_{metric_name}{suffix}": value
        for name, values in metrics.items()
        for metric_name, value in values.items()
    }
