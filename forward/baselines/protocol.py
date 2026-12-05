from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from tide_hms.data import split_indices_from_manifest


DEFAULT_SPLIT_MANIFEST = Path("data/splits/formula_split_seed42.json")
MAX_EPOCHS = 600
EARLY_STOPPING_PATIENCE = 50
VALIDATION_INTERVAL = 10


def paper_split(records: Sequence[Mapping[str, object]], manifest: str | Path) -> dict[str, list[int]]:
    train, val, test = split_indices_from_manifest(records, manifest)
    return {"train": train, "val": val, "test": test}
