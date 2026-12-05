import json
from pathlib import Path

from tc_gem.evaluation import aggregate_candidate_errors, target_metrics


def test_target_metrics():
    result = target_metrics([[0.1] * 5, [0.3] * 5, [0.2] * 5], [0.0] * 5)
    assert result == {"best": 0.1, "top10": 0.20000000000000004, "mean": 0.20000000000000004}


def test_toy_fixture():
    path = Path(__file__).parents[1] / "data/toy/evaluation.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = aggregate_candidate_errors(payload["candidate_groups"], payload["targets"])
    assert abs(result["best"] - 0.1) < 1e-12
    assert abs(result["top10"] - 0.15) < 1e-12
    assert abs(result["mean"] - 0.15) < 1e-12
