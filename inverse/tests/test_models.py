import gc

import torch

from tc_gem.forward import FrozenForwardModel
from tc_gem.models import ConditionalPriorVAE, ConditionalUNet1D, FMTC, LatentPropertySurrogate, TCGEM
from tc_gem.representation import CSCAE128DirectBowDecoder


def parameter_count(model):
    count = sum(parameter.numel() for parameter in model.parameters())
    del model
    gc.collect()
    return count


def test_reported_parameter_counts():
    assert parameter_count(TCGEM()) == 6_792_328
    assert parameter_count(FMTC()) == 6_555_008
    assert parameter_count(ConditionalUNet1D()) == 16_854_657
    assert parameter_count(ConditionalPriorVAE()) == 674_304
    assert parameter_count(LatentPropertySurrogate()) == 2_419_973
    assert parameter_count(FrozenForwardModel()) == 1_170_313


def test_tc_gem_shape_and_time_contract():
    model = TCGEM().eval()
    with torch.no_grad():
        result = model(torch.tensor([0.0, 1.0]), torch.zeros(2, 1, 128), torch.zeros(2, 7))
    assert result.shape == (2, 1, 128)
    assert torch.isfinite(result).all()


def test_decoder_enforces_sparse_support_and_single_salt():
    decoder = CSCAE128DirectBowDecoder(solvent_input_mode="none").eval()
    with torch.no_grad():
        result = decoder.predict(torch.randn(8, 128))
    solvent, salt = result["bow_vec"].split((67, 9), dim=-1)
    assert torch.allclose(solvent.sum(-1), torch.ones(8))
    assert torch.allclose(salt.sum(-1), torch.ones(8))
    assert torch.equal((solvent > 0).sum(-1), result["solvent_count"])
    assert torch.equal((salt > 0).sum(-1), torch.ones(8, dtype=torch.long))
