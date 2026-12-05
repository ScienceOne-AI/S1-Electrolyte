import json
from pathlib import Path

from tc_gem.data.corpus import CorpusRecipe


def test_frozen_corpus_count_contract():
    recipe = CorpusRecipe()
    enumerated_unary = 66 * 9
    enumerated_binary = (66 * 65 // 2) * 9
    stratified = 4 * 3000
    random_fill = recipe.composition_coverage - enumerated_unary - enumerated_binary - stratified
    total = (
        recipe.composition_coverage
        + 7 * recipe.temperature_sweep_compositions
        + 7 * recipe.molality_sweep_compositions
        + recipe.coupled_extreme
        + recipe.anchors
    )
    assert (enumerated_unary, enumerated_binary, stratified, random_fill) == (594, 19305, 12000, 11501)
    assert total == recipe.total == 70000


def test_vocabulary_contract():
    root = Path(__file__).parents[1] / "vocab"
    solvents = json.loads((root / "solvents.json").read_text(encoding="utf-8"))
    salts = json.loads((root / "salts.json").read_text(encoding="utf-8"))
    assert len(solvents) == 67
    assert len([item for item in solvents if ";" not in item["name"]]) == 66
    assert len(salts) == 9
