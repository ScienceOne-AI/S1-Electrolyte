import argparse
import copy
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONVERT_SCRIPT = ROOT / "scripts" / "prepare_data" / "convert_formula_json_for_prediction.py"
PREPARE_SCRIPT = ROOT / "scripts" / "prepare_data" / "prepare_data.py"
PREDICT_SCRIPT = ROOT / "scripts" / "test_results" / "predict.py"
BASE_PREDICT_CONFIG = ROOT / "config" / "test_results" / "200data_predict_config.yaml"


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def rel_path(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def run_cmd(cmd):
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (ROOT.as_posix() if not existing_pythonpath else
                         ROOT.as_posix() + os.pathsep + existing_pythonpath)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def write_prepare_config(output_dir):
    config = {
        "json_path": rel_path(output_dir / "data.json"),
        "save_dir": rel_path(output_dir),
        "data_cls": "FormulaData",
        "key_map": {
            "concentration": "salt_molar_ratio",
            "temperature": "temperature",
        },
    }
    config_path = output_dir / "formula_config.yaml"
    with config_path.open("w") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    return config_path


def write_predict_config(output_dir, ckpt_path, base_config_path):
    with base_config_path.open() as file:
        config = yaml.safe_load(file)

    config = copy.deepcopy(config)
    config["ckpt_path"] = rel_path(ckpt_path)
    config["save_dir"] = rel_path(output_dir)
    config["output_path"] = rel_path(output_dir / "output.json")

    config_path = output_dir / "predict_config.yaml"
    with config_path.open("w") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    return config_path


def get_nested(entry, dotted_key):
    current = entry
    for key in dotted_key.split("."):
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def evaluate(output_json, true_key):
    with output_json.open() as file:
        rows = json.load(file)

    records = []
    for idx, row in enumerate(rows, start=1):
        pred = row.get("conductivity_pred")
        true = get_nested(row, true_key)
        error = None if pred is None or true is None else pred - true
        records.append({
            "index": idx,
            "system": row.get("system"),
            "temperature_C": row.get("temperature"),
            "salt_molar_ratio": row.get("salt_molar_ratio"),
            "conductivity_pred_mS_cm": pred,
            "conductivity_true_mS_cm": true,
            "error_pred_minus_true": error,
            "abs_error": None if error is None else abs(error),
            "not_convergence": row.get("not_convergence"),
        })

    paired = [
        record for record in records
        if record["conductivity_pred_mS_cm"] is not None
        and record["conductivity_true_mS_cm"] is not None
    ]
    y_pred = [record["conductivity_pred_mS_cm"] for record in paired]
    y_true = [record["conductivity_true_mS_cm"] for record in paired]

    metrics = {
        "output_json": rel_path(output_json),
        "total_rows": len(rows),
        "paired_count": len(paired),
        "missing_prediction_count":
        sum(record["conductivity_pred_mS_cm"] is None for record in records),
        "missing_true_count":
        sum(record["conductivity_true_mS_cm"] is None for record in records),
        "true_key": true_key,
    }

    if paired:
        n = len(paired)
        mse = sum((p - t)**2 for p, t in zip(y_pred, y_true)) / n
        rmse = mse**0.5
        mae = sum(abs(p - t) for p, t in zip(y_pred, y_true)) / n
        mean_true = sum(y_true) / n
        ss_res = sum((p - t)**2 for p, t in zip(y_pred, y_true))
        ss_tot = sum((t - mean_true)**2 for t in y_true)
        metrics.update({
            "r2": None if ss_tot == 0 else 1 - ss_res / ss_tot,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
        })
    else:
        metrics.update({"r2": None, "mse": None, "rmse": None, "mae": None})

    return records, metrics


def write_evaluation(output_dir, records, metrics):
    csv_path = output_dir / "pred_vs_true.csv"
    metrics_path = output_dir / "metrics.json"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    with metrics_path.open("w") as file:
        json.dump(metrics, file, indent=2)

    return csv_path, metrics_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw electrolyte JSON, predict conductivity, and evaluate."
    )
    parser.add_argument("--input", required=True, help="Raw JSON input path.")
    parser.add_argument("--output-dir",
                        required=True,
                        help="Output directory for all generated files.")
    parser.add_argument("--ckpt-path",
                        default="ckpts/formula",
                        help="Formula checkpoint directory.")
    parser.add_argument("--base-predict-config",
                        default=BASE_PREDICT_CONFIG.as_posix(),
                        help="Predict config containing the model block.")
    parser.add_argument("--true-key",
                        default="exp_properties.exp_conductivity_mS_cm",
                        help="Dotted key for true conductivity.")
    parser.add_argument("--num-workers",
                        type=int,
                        default=4,
                        help="Preprocessing worker processes.")
    args = parser.parse_args()

    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = resolve_path(args.ckpt_path)
    base_predict_config = resolve_path(args.base_predict_config)

    run_cmd([
        sys.executable,
        rel_path(CONVERT_SCRIPT),
        "--input",
        args.input,
        "--output-dir",
        rel_path(output_dir),
    ])

    prepare_config = write_prepare_config(output_dir)
    predict_config = write_predict_config(output_dir, ckpt_path,
                                          base_predict_config)

    run_cmd([
        sys.executable,
        rel_path(PREPARE_SCRIPT),
        "--conf",
        rel_path(prepare_config),
        "--data_type",
        "formula",
        "--num_workers",
        str(args.num_workers),
    ])
    run_cmd([
        sys.executable,
        rel_path(PREDICT_SCRIPT),
        "--conf",
        rel_path(predict_config),
    ])

    output_json = output_dir / "output.json"
    records, metrics = evaluate(output_json, args.true_key)
    csv_path, metrics_path = write_evaluation(output_dir, records, metrics)

    print("Prediction finished")
    print(f"output_json: {rel_path(output_json)}")
    print(f"pred_vs_true_csv: {rel_path(csv_path)}")
    print(f"metrics_json: {rel_path(metrics_path)}")
    print(f"total_rows: {metrics['total_rows']}")
    print(f"paired_count: {metrics['paired_count']}")
    print(f"R2: {metrics['r2']}")
    print(f"MSE: {metrics['mse']}")
    print(f"RMSE: {metrics['rmse']}")
    print(f"MAE: {metrics['mae']}")


if __name__ == "__main__":
    main()

