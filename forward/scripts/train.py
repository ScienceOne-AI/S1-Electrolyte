from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tide_hms.training import TrainingConfig, run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the no-pretraining, TIDE, or TIDE-HMS paper variant.")
    parser.add_argument("--source-json", required=True)
    parser.add_argument("--traj-root", default="data/traj")
    parser.add_argument("--cache-root", default="data/cache")
    parser.add_argument("--output-dir", default="outputs/tide_hms")
    parser.add_argument("--split-manifest", default="data/splits/formula_split_seed42.json")
    parser.add_argument("--n-frames", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--gnn-hidden-dim", type=int, default=128)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument("--aggregation-heads", type=int, default=4)
    parser.add_argument("--aggregation-layers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrain-epochs", type=int, default=600)
    parser.add_argument("--finetune-epochs", type=int, default=600)
    parser.add_argument("--finetune-early-stopping-patience", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--method", choices=("none", "tide", "tide_hms"), default="tide_hms")
    parser.add_argument("--backbone", choices=("morgan_ws", "morgan_sa", "gnn_ws", "gnn_sa"), default="gnn_sa")
    parser.add_argument(
        "--exclude-target",
        action="append",
        choices=("atom", "functional_group", "molecule", "formula"),
        default=[],
        help="Remove one trajectory scale; repeat only for non-paper diagnostic runs.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = TrainingConfig(
        source_json=args.source_json,
        traj_root=args.traj_root,
        cache_root=args.cache_root,
        output_dir=args.output_dir,
        split_manifest=args.split_manifest,
        n_frames=args.n_frames,
        hidden_dim=args.hidden_dim,
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_layers=args.gnn_layers,
        aggregation_heads=args.aggregation_heads,
        aggregation_layers=args.aggregation_layers,
        batch_size=args.batch_size,
        pretrain_epochs=args.pretrain_epochs,
        finetune_epochs=args.finetune_epochs,
        finetune_early_stopping_patience=args.finetune_early_stopping_patience,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        validation_interval=args.validation_interval,
        seed=args.seed,
        device=args.device,
        method=args.method,
        excluded_targets=tuple(args.exclude_target),
        backbone=args.backbone,
    )
    result = run_training(config)
    print(json.dumps({"model_name": result["config"]["model_name"], "output_dir": args.output_dir}, indent=2))


if __name__ == "__main__":
    main()
