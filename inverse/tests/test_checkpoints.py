from pathlib import Path

import pytest
import torch

from tc_gem.forward import FrozenForwardModel
from tc_gem.models import TCGEM
from tc_gem.representation import CSCAE128DirectBowDecoder


ROOT = Path(__file__).parents[1]


def payload(path):
    if not path.exists():
        pytest.skip(f"optional full working-copy weight is absent: {path.name}")
    return torch.load(path, map_location="cpu", weights_only=False)


def test_tc_gem_checkpoint_strict_load():
    item = payload(ROOT / "checkpoints/models/tc_ood/tc_gem_seed2.pt")
    TCGEM().load_state_dict(item["state_dict"], strict=True)


def test_decoder_checkpoint_strict_load():
    item = payload(ROOT / "checkpoints/decoder.pt")
    CSCAE128DirectBowDecoder(solvent_input_mode="none").load_state_dict(item["state_dict"], strict=True)


def test_forward_checkpoint_strict_load():
    item = payload(ROOT / "checkpoints/forward_evaluator.pt")
    FrozenForwardModel().load_state_dict(item["state_dict"], strict=True)
