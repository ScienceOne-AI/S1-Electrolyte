"""The shared latent dataset must train every family and ablation."""

import importlib.util
from pathlib import Path

import pytest
import torch


SPEC = importlib.util.spec_from_file_location(
    "generator_trainer", Path(__file__).parents[1] / "scripts/train_generator.py"
)
TRAINER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAINER)


class DifferentiableProperties(torch.nn.Module):
    def forward(self, latent, raw_tc):
        return latent[:, :5] + raw_tc.mean(-1, keepdim=True) / 100.0

    def normalize_properties(self, values):
        return values


@pytest.mark.parametrize("method,ablation", [
    ("tc_gem", "full"), ("tc_gem", "no_backbone"),
    ("tc_gem", "no_timestep"), ("tc_gem", "no_endpoint"),
    ("fm_tc", "full"), ("ddpm_tc", "full"), ("cvae_tc", "full"),
])
def test_shared_dataset_has_finite_training_gradients(method, ablation):
    model = TRAINER.build_model(method, ablation)
    batch = dict(latent=torch.randn(2, 128), condition=torch.randn(2, 7),
                 raw_tc=torch.tensor([[25.0, 1.0], [40.0, 0.5]]),
                 raw_properties=torch.randn(2, 5))
    endpoint = method == "tc_gem" and ablation != "no_endpoint"
    loss = TRAINER.batch_loss(method, model, batch, 1,
                              DifferentiableProperties() if endpoint else None,
                              0.02 if endpoint else 0.0, ablation)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
