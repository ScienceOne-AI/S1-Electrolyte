"""Leakage-checked target constructors for the three frozen target sets."""

from __future__ import annotations

import random


TEMPERATURE_BINS = ((-40, -25), (-25, -10), (-10, 10), (10, 30), (30, 50), (50, 65), (65, 80))
MOLALITY_BINS = ((0.10, 0.25), (0.25, 0.45), (0.45, 0.65), (0.65, 0.85), (0.85, 1.00))


def _sample(records, count, rng):
    if len(records) < count:
        raise ValueError(f"need {count} records but only {len(records)} satisfy the target stratum")
    return rng.sample(records, count)


def _pair_key(record):
    formula = tuple(sorted((item["name"].lower().replace("_", " "), round(float(item["molar_ratio"]), 4)) for item in record["solvents"]))
    salt = tuple(sorted(item["name"].lower().replace("_", " ") for item in record["salts"]))
    return formula, salt, round(float(record["temperature_celsius"]), 4), round(float(record["salt_molar_ratio"]), 6)


def _without_leakage(pool, training):
    forbidden = {_pair_key(record) for record in training}
    return [record for record in pool if _pair_key(record) not in forbidden]


def build_dense_id(retained_pool, training_records, seed=42):
    return _sample(_without_leakage(retained_pool, training_records), 120, random.Random(seed))


def build_tc_ood(retained_pool, center_training, seed=42):
    rng = random.Random(seed)
    pool = _without_leakage(retained_pool, center_training)
    strata = (
        [r for r in pool if r["temperature_celsius"] < -10 and 0.25 <= r["salt_molar_ratio"] <= 0.85],
        [r for r in pool if r["temperature_celsius"] > 50 and 0.25 <= r["salt_molar_ratio"] <= 0.85],
        [r for r in pool if r["salt_molar_ratio"] < 0.25 and -10 <= r["temperature_celsius"] <= 50],
        [r for r in pool if r["salt_molar_ratio"] > 0.85 and -10 <= r["temperature_celsius"] <= 50],
    )
    return [record for stratum in strata for record in _sample(stratum, 30, rng)]


def build_regional_grid(retained_pool, center_training, seed=42):
    rng = random.Random(seed)
    pool = _without_leakage(retained_pool, center_training)
    targets = []
    for temperature in TEMPERATURE_BINS:
        for molality in MOLALITY_BINS:
            cell = [r for r in pool if temperature[0] <= r["temperature_celsius"] <= temperature[1] and molality[0] <= r["salt_molar_ratio"] <= molality[1]]
            targets.extend(_sample(cell, 30, rng))
    return targets
