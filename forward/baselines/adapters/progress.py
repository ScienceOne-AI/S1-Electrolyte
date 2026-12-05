from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Mapping


def write_progress(
    output_dir: Path,
    *,
    stage: str,
    current: int,
    total: int,
    unit: str,
    best_step: int | None = None,
    best_metric: float | None = None,
    latest_metric: float | None = None,
    message: str = "",
    metrics: Mapping[str, object] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_total = max(0, int(total))
    safe_current = max(0, int(current))
    percent = 100.0 if safe_total == 0 and stage == "completed" else (
        min(100.0, 100.0 * safe_current / safe_total) if safe_total > 0 else 0.0
    )
    payload = {
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stage": stage,
        "current": safe_current,
        "total": safe_total,
        "unit": unit,
        "percent": percent,
        "best_step": best_step,
        "best_metric": best_metric,
        "latest_metric": latest_metric,
        "message": message,
        "metrics": dict(metrics or {}),
    }
    json_path = output_dir / "progress.json"
    json_tmp = json_path.with_suffix(f".json.tmp.{os.getpid()}")
    json_tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(json_tmp, json_path)

    fields = [
        payload["updated_at"],
        stage,
        str(safe_current),
        str(safe_total),
        unit,
        f"{percent:.2f}",
        "-" if best_step is None else str(best_step),
        "-" if best_metric is None else f"{best_metric:.10g}",
        "-" if latest_metric is None else f"{latest_metric:.10g}",
        message.replace("\t", " ").replace("\n", " ") or "-",
    ]
    tsv_path = output_dir / "progress.tsv"
    tsv_tmp = tsv_path.with_suffix(f".tsv.tmp.{os.getpid()}")
    tsv_tmp.write_text(
        "updated_at\tstage\tcurrent\ttotal\tunit\tpercent\tbest_step\tbest_metric\tlatest_metric\tmessage\n"
        + "\t".join(fields)
        + "\n",
        encoding="utf-8",
    )
    os.replace(tsv_tmp, tsv_path)
