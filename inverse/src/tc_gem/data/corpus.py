"""Composition and operating-condition construction for the 70k corpus."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class CorpusRecipe:
    seed: int = 20260610
    total: int = 70000
    temperature_min: float = -40.0
    temperature_max: float = 80.0
    molality_min: float = 0.10
    molality_max: float = 1.00
    min_solvent_ratio: float = 0.02
    ratio_alpha: float = 1.5
    composition_coverage: int = 43400
    temperature_sweep_compositions: int = 1200
    molality_sweep_compositions: int = 1200
    coupled_extreme: int = 5600
    anchors: int = 4200


TC_CELLS = [
    ((-40, -20), (0.10, 0.25), 1), ((-40, -20), (0.25, 0.45), 1),
    ((-40, -20), (0.45, 0.70), 2), ((-40, -20), (0.70, 0.85), 2),
    ((-40, -20), (0.85, 1.00), 2), ((-20, 0), (0.10, 0.25), 1),
    ((-20, 0), (0.25, 0.45), 2), ((-20, 0), (0.45, 0.70), 4),
    ((-20, 0), (0.70, 0.85), 4), ((-20, 0), (0.85, 1.00), 1),
    ((0, 30), (0.10, 0.25), 4), ((0, 30), (0.25, 0.45), 7),
    ((0, 30), (0.45, 0.70), 15), ((0, 30), (0.70, 0.85), 7),
    ((0, 30), (0.85, 1.00), 4), ((30, 60), (0.10, 0.25), 4),
    ((30, 60), (0.25, 0.45), 5), ((30, 60), (0.45, 0.70), 9),
    ((30, 60), (0.70, 0.85), 7), ((30, 60), (0.85, 1.00), 5),
    ((60, 80), (0.10, 0.25), 2), ((60, 80), (0.25, 0.45), 2),
    ((60, 80), (0.45, 0.70), 3), ((60, 80), (0.70, 0.85), 3),
    ((60, 80), (0.85, 1.00), 5),
]


def _allocate(total, weights):
    raw = np.asarray(weights, dtype=float) / sum(weights) * total
    counts = np.floor(raw).astype(int)
    for index in np.argsort(raw - counts)[::-1][: total - int(counts.sum())]:
        counts[index] += 1
    return counts.tolist()


def _condition_grid(rng, total):
    pairs = []
    for (temperature, molality, _), count in zip(
        TC_CELLS, _allocate(total, [cell[2] for cell in TC_CELLS])
    ):
        pairs.extend(
            (rng.uniform(*temperature), rng.uniform(*molality)) for _ in range(count)
        )
    rng.shuffle(pairs)
    return pairs


def _ratios(np_rng, count, recipe):
    values = np_rng.dirichlet(np.ones(count) * recipe.ratio_alpha)
    values = np.maximum(values, recipe.min_solvent_ratio)
    return (values / values.sum()).tolist()


def _composition(rng, np_rng, solvents, salts, recipe, count=None):
    if count is None:
        count = rng.choices(range(1, 7), weights=(0.08, 0.38, 0.18, 0.14, 0.11, 0.11))[0]
    chosen = rng.sample(solvents, count)
    return chosen, _ratios(np_rng, count, recipe), rng.choice(salts)


def _record(index, strategy, solvents, ratios, salt, temperature, molality):
    temperature = float(temperature)
    molality = float(molality)
    return {
        "record_id": f"corpus_{index:05d}",
        "construction_strategy": strategy,
        "solvents": [
            {"name": item["name"], "smiles": item["smiles"], "molar_ratio": float(ratio)}
            for item, ratio in zip(solvents, ratios)
        ],
        "salts": [{"name": salt["name"], "smiles": salt["smiles"], "molar_ratio": 1.0}],
        "temperature": (temperature + 273.15) / 373.15,
        "temperature_celsius": temperature,
        "temperature_kelvin": temperature + 273.15,
        "inverse_temperature": 1.0 / (temperature + 273.15),
        "concentration": molality,
        "salt_molar_ratio": molality,
        "log_concentration": math.log(max(molality, 1e-8)),
        "concentration_over_temperature": molality / (temperature + 273.15),
    }


def _anchor(anchor, rng, np_rng, solvent_by_name, salts, recipe):
    components = anchor["solvents"]
    names = [item["name"] for item in components]
    base = np.asarray([float(item["molar_ratio"]) for item in components])
    base = base / base.sum()
    noisy = 0.8 * base + 0.2 * np_rng.dirichlet(np.ones(len(base)) * 20.0)
    noisy = np.maximum(noisy, recipe.min_solvent_ratio)
    temperature = float(anchor.get("temperature_celsius", 25.0)) + rng.gauss(0, 5)
    molality = float(anchor.get("salt_molar_ratio", anchor.get("concentration", 0.6))) + rng.gauss(0, 0.08)
    return (
        [solvent_by_name[name] for name in names],
        (noisy / noisy.sum()).tolist(),
        rng.choice(salts),
        min(max(temperature, recipe.temperature_min), recipe.temperature_max),
        min(max(molality, recipe.molality_min), recipe.molality_max),
    )


def build_corpus(
    solvent_vocab: Sequence[dict],
    salt_vocab: Sequence[dict],
    *,
    private_anchors: Sequence[dict] | None,
    recipe=CorpusRecipe(),
):
    solvents = [item for item in solvent_vocab if ";" not in item["name"]]
    salts = list(salt_vocab)
    if len(solvents) != 66 or len(salts) != 9:
        raise ValueError("the frozen corpus contract requires 66 solvents and 9 salts")
    if not private_anchors:
        raise ValueError("private_anchors is required to reproduce the final 4,200 anchor records")
    rng = random.Random(recipe.seed)
    np_rng = np.random.default_rng(recipe.seed)
    conditions = _condition_grid(rng, recipe.composition_coverage)
    records = []

    def add(strategy, components, ratios, salt, temperature, molality):
        records.append(_record(len(records), strategy, components, ratios, salt, temperature, molality))

    cursor = 0
    for salt in salts:
        for solvent in solvents:
            add("enumerated_unary", [solvent], [1.0], salt, *conditions[cursor]); cursor += 1
        for first, second in itertools.combinations(solvents, 2):
            add("enumerated_binary", [first, second], _ratios(np_rng, 2, recipe), salt, *conditions[cursor]); cursor += 1
    for count in range(3, 7):
        for _ in range(3000):
            components, ratios, salt = _composition(rng, np_rng, solvents, salts, recipe, count)
            add(f"stratified_{count}_solvent", components, ratios, salt, *conditions[cursor]); cursor += 1
    while len(records) < recipe.composition_coverage:
        components, ratios, salt = _composition(rng, np_rng, solvents, salts, recipe)
        add("random_fill", components, ratios, salt, *conditions[cursor]); cursor += 1
    for _ in range(recipe.temperature_sweep_compositions):
        components, ratios, salt = _composition(rng, np_rng, solvents, salts, recipe)
        molality = rng.uniform(0.45, 0.75)
        for temperature in (-40, -20, 0, 25, 40, 60, 80):
            add("temperature_sweep", components, ratios, salt, min(max(temperature + rng.uniform(-1, 1), -40), 80), molality)
    for _ in range(recipe.molality_sweep_compositions):
        components, ratios, salt = _composition(rng, np_rng, solvents, salts, recipe)
        temperature = rng.uniform(15, 35)
        for molality in (0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.00):
            add("molality_sweep", components, ratios, salt, temperature, min(max(molality + rng.uniform(-0.015, 0.015), 0.1), 1.0))
    extremes = (((-40, -20), (0.85, 1)), ((60, 80), (0.85, 1)), ((-40, -20), (0.1, 0.25)), ((60, 80), (0.1, 0.25)), ((-20, 0), (0.7, 0.85)), ((30, 60), (0.85, 1)))
    for _ in range(recipe.coupled_extreme):
        components, ratios, salt = _composition(rng, np_rng, solvents, salts, recipe)
        temperature_range, molality_range = rng.choice(extremes)
        add("coupled_extreme", components, ratios, salt, rng.uniform(*temperature_range), rng.uniform(*molality_range))
    solvent_by_name = {item["name"]: item for item in solvents}
    for _ in range(recipe.anchors):
        components, ratios, salt, temperature, molality = _anchor(rng.choice(private_anchors), rng, np_rng, solvent_by_name, salts, recipe)
        add("real_anchor", components, ratios, salt, temperature, molality)
    if len(records) != recipe.total:
        raise AssertionError(f"constructed {len(records)} records instead of {recipe.total}")
    counts = Counter(item["construction_strategy"] for item in records)
    return records, dict(counts)
