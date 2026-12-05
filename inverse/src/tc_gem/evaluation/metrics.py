"""Metrics reported in the main paper and appendix."""

from __future__ import annotations

import numpy as np


def target_metrics(candidate_properties, target_properties, top_k=10):
    candidates = np.asarray(candidate_properties, dtype=float)
    target = np.asarray(target_properties, dtype=float)
    if candidates.ndim != 2 or candidates.shape[1] != 5 or target.shape != (5,):
        raise ValueError("expected candidates [N,5] and target [5]")
    errors = np.abs(candidates - target).mean(axis=1)
    ordered = np.sort(errors)
    return {
        "best": float(ordered[0]),
        "top10": float(ordered[: min(top_k, len(ordered))].mean()),
        "mean": float(ordered.mean()),
    }


def aggregate_candidate_errors(candidate_groups, targets):
    rows = [target_metrics(candidates, target) for candidates, target in zip(candidate_groups, targets)]
    return {key: float(np.mean([row[key] for row in rows])) for key in ("best", "top10", "mean")}
