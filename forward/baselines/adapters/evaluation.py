from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def metric_values(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    residual = predictions - targets
    mse = float(np.mean(np.square(residual)))
    denominator = float(np.sum(np.square(targets - targets.mean())))
    return {
        "r2": float(1.0 - np.sum(np.square(residual)) / denominator) if denominator > 0.0 else float("nan"),
        "rmse": float(math.sqrt(mse)),
        "mae": float(np.mean(np.abs(residual))),
        "mape": float(np.mean(np.abs(residual) / np.maximum(np.abs(targets), 1e-12)) * 100.0),
    }


def inverse_transform_arrays(
    transformed_predictions: np.ndarray,
    transformed_targets: np.ndarray,
    property_names: Sequence[str],
    transform_params: Mapping[str, Mapping[str, object]],
    inverse_transform_value,
) -> tuple[np.ndarray, np.ndarray]:
    original_targets = np.empty_like(transformed_targets, dtype=np.float64)
    original_predictions = np.empty_like(transformed_predictions, dtype=np.float64)
    for target_index, name in enumerate(property_names):
        original_targets[:, target_index] = [
            inverse_transform_value(name, value, transform_params)
            for value in transformed_targets[:, target_index]
        ]
        original_predictions[:, target_index] = [
            inverse_transform_value(name, value, transform_params)
            for value in transformed_predictions[:, target_index]
        ]
    return original_predictions, original_targets


def macro_r2_from_transformed(
    transformed_predictions: np.ndarray,
    transformed_targets: np.ndarray,
    property_names: Sequence[str],
    transform_params: Mapping[str, Mapping[str, object]],
    inverse_transform_value,
) -> float:
    predictions, targets = inverse_transform_arrays(
        transformed_predictions,
        transformed_targets,
        property_names,
        transform_params,
        inverse_transform_value,
    )
    values = [metric_values(predictions[:, index], targets[:, index])["r2"] for index in range(len(property_names))]
    return float(np.mean(values))


def build_evaluation(
    transformed_predictions: np.ndarray,
    transformed_targets: np.ndarray,
    split: Mapping[str, Sequence[int]],
    property_names: Sequence[str],
    raw_records: Sequence[Mapping[str, object]],
    transform_params: Mapping[str, Mapping[str, object]],
    inverse_transform_value,
) -> tuple[dict, pd.DataFrame]:
    original_predictions, original_targets = inverse_transform_arrays(
        transformed_predictions,
        transformed_targets,
        property_names,
        transform_params,
        inverse_transform_value,
    )
    rows = []
    metrics = {}
    for split_name, indices in split.items():
        split_metrics = {}
        index_array = np.asarray(indices, dtype=np.int64)
        for target_index, name in enumerate(property_names):
            split_metrics[name] = metric_values(
                original_predictions[index_array, target_index],
                original_targets[index_array, target_index],
            )
            for index in indices:
                rows.append(
                    {
                        "record_index": index,
                        "system": raw_records[index]["system"],
                        "temperature_K": float(raw_records[index]["temperature_K"]),
                        "split": split_name,
                        "target": name,
                        "true_transformed": float(transformed_targets[index, target_index]),
                        "pred_transformed": float(transformed_predictions[index, target_index]),
                        "true": float(original_targets[index, target_index]),
                        "pred": float(original_predictions[index, target_index]),
                    }
                )
        metrics[split_name] = split_metrics
    metrics["test_macro"] = {
        metric_name: float(np.mean([values[metric_name] for values in metrics["test"].values()]))
        for metric_name in ("r2", "rmse", "mae", "mape")
    }
    metrics["val_macro"] = {
        metric_name: float(np.mean([values[metric_name] for values in metrics["val"].values()]))
        for metric_name in ("r2", "rmse", "mae", "mape")
    }
    return metrics, pd.DataFrame(rows)


def write_evaluation_bundle(
    output_dir: Path,
    tag: str,
    transformed_predictions: np.ndarray,
    transformed_targets: np.ndarray,
    split: Mapping[str, Sequence[int]],
    property_names: Sequence[str],
    raw_records: Sequence[Mapping[str, object]],
    transform_params: Mapping[str, Mapping[str, object]],
    inverse_transform_value,
    write_legacy_aliases: bool = False,
) -> dict:
    metrics, rows = build_evaluation(
        transformed_predictions,
        transformed_targets,
        split,
        property_names,
        raw_records,
        transform_params,
        inverse_transform_value,
    )
    rows.to_csv(output_dir / f"predictions_{tag}.csv", index=False)
    (output_dir / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if write_legacy_aliases:
        rows.to_csv(output_dir / "predictions.csv", index=False)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
