from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tide_hms.data import load_formula_records, normalize_raw_record, save_split_manifest, split_records_by_formula
from tide_hms.training import _index_cases, _record_key
from tide_hms.trajectory import cache_case_from_tpr_xtc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build TIDE-HMS four-scale trajectory caches and formula split manifest.")
    parser.add_argument("--source-json", required=True)
    parser.add_argument("--traj-root", default="data/traj")
    parser.add_argument("--cache-root", default="data/cache")
    parser.add_argument("--split-manifest", default="data/splits/formula_split_seed42.json")
    parser.add_argument("--n-frames", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature-tolerance", type=float, default=0.5)
    parser.add_argument("--target-device", default="cpu")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    records = [normalize_raw_record(record) for record in load_formula_records(args.source_json)]
    trajectory_index = _index_cases(args.traj_root)
    selected = []
    for record in records:
        system, temperature = _record_key(record)
        candidates = trajectory_index.get(system, [])
        if not candidates:
            continue
        closest_temperature, case_name = min(candidates, key=lambda item: abs(item[0] - temperature))
        if abs(closest_temperature - temperature) > args.temperature_tolerance:
            continue
        cache_path = Path(args.cache_root) / case_name / f"traj_cache_{args.n_frames}f.npz"
        if args.force and cache_path.exists():
            cache_path.unlink()
        cache_case_from_tpr_xtc(
            case_name=case_name,
            traj_root=args.traj_root,
            cache_root=args.cache_root,
            n_frames=args.n_frames,
            target_device=args.target_device,
        )
        selected.append(record)
    if not selected:
        raise ValueError("No records were matched to readable trajectory directories")
    split = split_records_by_formula(selected, seed=args.seed)
    save_split_manifest(args.split_manifest, split, args.seed)
    print({"cached_records": len(selected), "split_manifest": str(Path(args.split_manifest))})


if __name__ == "__main__":
    main()
