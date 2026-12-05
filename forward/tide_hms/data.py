from __future__ import annotations

import json
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from rdkit import Chem


PROPERTY_NAMES = (
    "density",
    "dielectric_constant",
    "viscosity",
    "diffusion_coefficient",
    "conductivity",
)


PROPERTY_SOURCES = {
    "density": "density_g_cm3",
    "dielectric_constant": "dielectric_constant",
    "viscosity": "viscosity_greenkubo_mpas",
    "diffusion_coefficient": "self_diff_coefficients_m2_s",
    "conductivity": "conductivity_ne_mS_cm",
}


PROPERTY_SOURCE_ALIASES = {
    "diffusion_coefficient": (
        "self_diff_coefficients_m2_s",
        "self_diff_coefficients_A2_ps",
    ),
}

SYSTEM_SPLIT_GROUPING = "unordered_canonical_component_identities"
SYSTEM_SPLIT_SCHEMA_VERSION = 2


DEFAULT_TRANSFORM_TYPES = {
    "density": "zscore",
    "dielectric_constant": "log1p_zscore",
    "viscosity": "log1p_zscore",
    "diffusion_coefficient": "log10_zscore",
    "conductivity": "log1p_zscore",
}


@dataclass
class RecordSplit:
    train: list[dict]
    val: list[dict]
    test: list[dict]


def _canonical_smiles(smiles: object) -> str:
    text = str(smiles or "").strip()
    molecule = Chem.MolFromSmiles(text)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else text


def _component_identities(record: Mapping[str, object], field: str, component_type: str) -> list[str]:
    components = [component for component in (record.get(field) or []) if isinstance(component, Mapping)]
    values = []
    for component in components:
        smiles = str(component.get("smiles", ""))
        if component_type == "salt":
            smiles = _strip_disconnected_lithium(smiles)
        values.append(_canonical_smiles(smiles))
    return sorted(set(values))


def formula_signature(record: Mapping[str, object]) -> dict:
    return {
        "solvents": _component_identities(record, "solvents", "solvent"),
        "salts": _component_identities(record, "salts", "salt"),
    }


def formula_id(record: Mapping[str, object]) -> str:
    payload = json.dumps(formula_signature(record), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def split_records_by_formula(records: list[dict], seed: int) -> RecordSplit:
    if not records:
        raise ValueError("Cannot split an empty record list")
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(formula_id(record), []).append(record)
    group_ids = sorted(grouped)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(group_ids), generator=generator).tolist()
    shuffled = [group_ids[idx] for idx in order]
    n_total = len(shuffled)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.2)
    if n_total >= 3:
        n_train = max(1, n_train)
        n_val = max(1, n_val)
    n_test = n_total - n_train - n_val
    if n_total >= 3 and n_test == 0:
        n_test = 1
        n_train = max(1, n_train - 1)
    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train : n_train + n_val]
    test_ids = shuffled[n_train + n_val :]
    return RecordSplit(
        train=[record for group_id in train_ids for record in grouped[group_id]],
        val=[record for group_id in val_ids for record in grouped[group_id]],
        test=[record for group_id in test_ids for record in grouped[group_id]],
    )


def save_split_manifest(path: str | Path, split: RecordSplit, seed: int) -> None:
    payload = {
        "schema_version": SYSTEM_SPLIT_SCHEMA_VERSION,
        "seed": int(seed),
        "grouping": SYSTEM_SPLIT_GROUPING,
        "splits": {},
    }
    for split_name in ("train", "val", "test"):
        payload["splits"][split_name] = [
            {
                "system_id": formula_id(record),
                "system": record.get("system"),
                "temperature": record.get("temperature", record.get("temperature_K")),
            }
            for record in getattr(split, split_name)
        ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split_manifest(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {path}. Run scripts/preprocess.py once before training."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("splits"), dict):
        raise ValueError(f"Invalid split manifest: {path}")
    if (
        payload.get("schema_version") != SYSTEM_SPLIT_SCHEMA_VERSION
        or payload.get("grouping") != SYSTEM_SPLIT_GROUPING
    ):
        raise ValueError(
            f"Split manifest {path} does not use the paper's component-identity grouping; "
            "regenerate it with scripts/preprocess.py"
        )
    missing = {"train", "val", "test"} - set(payload["splits"])
    if missing:
        raise ValueError(f"Split manifest is missing splits: {sorted(missing)}")
    return payload


def split_indices_from_manifest(records: Sequence[Mapping[str, object]], path: str | Path) -> tuple[list[int], list[int], list[int]]:
    payload = load_split_manifest(path)
    memberships: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        entries = payload["splits"][split_name]
        if not isinstance(entries, list):
            raise ValueError(f"Manifest split {split_name!r} must be a list")
        memberships[split_name] = set()
        for entry in entries:
            if isinstance(entry, Mapping):
                identifier = entry.get("system_id")
                if identifier is None:
                    raise ValueError(f"Manifest split {split_name!r} contains an entry without system_id")
            else:
                identifier = entry
            memberships[split_name].add(str(identifier))
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = memberships[left] & memberships[right]
        if overlap:
            raise ValueError(f"Formula leakage between {left} and {right}: {sorted(overlap)[:5]}")
    known = set().union(*memberships.values())
    record_ids = [formula_id(record) for record in records]
    unknown = sorted(set(record_ids) - known)
    if unknown:
        raise ValueError(
            f"The split manifest does not cover {len(unknown)} system IDs; regenerate it for this dataset"
        )
    return tuple(
        [index for index, record_formula_id in enumerate(record_ids) if record_formula_id in memberships[name]]
        for name in ("train", "val", "test")
    )


def load_formula_records(path: str | Path) -> list[dict]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of records in {path}")
    return records


def load_target_transform_params(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_name(name: object) -> str:
    return str(name or "").strip().replace(" ", "_")


def _strip_disconnected_lithium(smiles: str) -> str:
    parts = [part for part in str(smiles or "").split(".") if part and part != "[Li+]"]
    return ".".join(parts) if parts else str(smiles or "")


def _source_for(raw: Mapping[str, object], name: str) -> str:
    computed = raw.get("computed_properties") or {}
    aliases = PROPERTY_SOURCE_ALIASES.get(name, ())
    for alias in aliases:
        if isinstance(computed, Mapping) and alias in computed:
            return alias
    if name == "viscosity":
        if "viscosity_greenkubo_mpas" not in computed and "viscosity_einstein_mpas" in computed:
            return "viscosity_einstein_mpas"
    return PROPERTY_SOURCES[name]


def _base_value(kind: str, value: float) -> float:
    if kind == "log1p_zscore":
        return math.log1p(float(value))
    if kind == "log_zscore":
        return math.log(float(value))
    if kind == "log10_zscore":
        return math.log10(float(value))
    return float(value)


def _transform_target(name: str, value: float, transform_params: Mapping[str, Mapping[str, object]] | None) -> float:
    if transform_params is None or name not in transform_params:
        return float(value)
    params = transform_params[name]
    base = _base_value(str(params.get("type", "zscore")), float(value))
    return (base - float(params["mean"])) / float(params["std"])


def fit_target_transform_params(raw_records: list[Mapping[str, object]]) -> dict:
    params = {}
    for name in PROPERTY_NAMES:
        kind = DEFAULT_TRANSFORM_TYPES[name]
        values = []
        for raw in raw_records:
            computed = raw.get("computed_properties") or {}
            if not isinstance(computed, Mapping):
                continue
            value = computed.get(_source_for(raw, name))
            if value is not None:
                values.append(_base_value(kind, float(value)))
        if not values:
            continue
        tensor = torch.tensor(values, dtype=torch.float32)
        std = float(tensor.std(unbiased=False))
        params[name] = {
            "type": kind,
            "mean": float(tensor.mean()),
            "std": std if std > 1e-12 else 1.0,
        }
    return params


def save_target_transform_params(path: str | Path, params: Mapping[str, Mapping[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2), encoding="utf-8")


def normalize_raw_record(
    raw: Mapping[str, object],
    transform_params: Mapping[str, Mapping[str, object]] | None = None,
) -> dict:
    computed = raw.get("computed_properties") or {}
    if not isinstance(computed, Mapping):
        computed = {}
    record = {
        "system": raw["system"],
        "temperature": float(raw["temperature_K"]),
        "solvents": [
            {
                "name": _clean_name(component.get("name")),
                "smiles": str(component.get("smiles", "")),
                "molar_ratio": float(component.get("solv_ratio", component.get("molar_ratio", 0.0)) or 0.0),
            }
            for component in (raw.get("solvents") or [])
            if isinstance(component, Mapping)
        ],
        "salts": [
            {
                "name": _clean_name(component.get("name")),
                "smiles": _strip_disconnected_lithium(str(component.get("smiles", ""))),
                "molar_ratio": float(component.get("salt_ratio", component.get("molar_ratio", 0.0)) or 0.0),
            }
            for component in (raw.get("salts") or [])
            if isinstance(component, Mapping)
        ],
        "salt_molar_ratio": float(computed.get("salt_molar_molality_mol_kg", 0.0) or 0.0),
    }
    for name in PROPERTY_NAMES:
        value = computed.get(_source_for(raw, name))
        if value is None:
            record[name] = 0.0
            record[f"{name}_mask"] = False
        else:
            record[name] = _transform_target(name, float(value), transform_params)
            record[f"{name}_mask"] = True
    return record


def load_any_formula_records(path: str | Path, transform_params_path: str | Path | None = None) -> list[dict]:
    records = load_formula_records(path)
    if not records:
        return []
    first = records[0]
    if "computed_properties" in first or "temperature_K" in first:
        transform_params = load_target_transform_params(transform_params_path)
        return [normalize_raw_record(record, transform_params=transform_params) for record in records]
    return records
