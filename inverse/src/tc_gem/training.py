"""Training objectives shared by the final flow models."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .models.diffusion import cosine_schedule


class ExponentialMovingAverage:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                self.state[key].lerp_(value.detach(), 1.0 - self.decay)
            else:
                self.state[key].copy_(value)


def sample_mixed_timesteps(batch_size: int, *, device, dtype, generator=None):
    choose_logit_normal = torch.rand(batch_size, device=device, generator=generator) < 0.5
    uniform = torch.rand(batch_size, device=device, dtype=dtype, generator=generator)
    normal = torch.randn(batch_size, device=device, dtype=dtype, generator=generator).sigmoid()
    return torch.where(choose_logit_normal, normal, uniform)


def flow_matching_loss(
    model,
    target_latent,
    condition,
    *,
    surrogate=None,
    raw_temperature_molality=None,
    raw_properties=None,
    property_weight: float = 0.0,
    smooth_l1_beta: float = 0.5,
    condition_dropout: float = 0.02,
    mixed_timesteps: bool = True,
    generator=None,
):
    batch_size = target_latent.size(0)
    time = (
        sample_mixed_timesteps(
            batch_size,
            device=target_latent.device,
            dtype=target_latent.dtype,
            generator=generator,
        )
        if mixed_timesteps
        else torch.rand(
            batch_size,
            device=target_latent.device,
            dtype=target_latent.dtype,
            generator=generator,
        )
    )
    noise = torch.randn(
        target_latent.shape,
        device=target_latent.device,
        dtype=target_latent.dtype,
        generator=generator,
    )
    path = (1.0 - time[:, None, None]) * noise + time[:, None, None] * target_latent
    target_velocity = target_latent - noise
    model_condition = condition
    if condition_dropout > 0:
        dropped = torch.rand(batch_size, device=condition.device, generator=generator) < condition_dropout
        model_condition = condition.masked_fill(dropped[:, None], 0.0)
    predicted_velocity = model(time, path, model_condition)
    flow_loss = F.smooth_l1_loss(predicted_velocity, target_velocity, beta=smooth_l1_beta)
    property_loss = flow_loss.new_zeros(())
    if surrogate is not None and property_weight > 0:
        if raw_temperature_molality is None or raw_properties is None:
            raise ValueError("raw T/C and raw properties are required with the property loss")
        endpoint = path + (1.0 - time[:, None, None]) * predicted_velocity
        predicted_properties = surrogate(endpoint[:, 0], raw_temperature_molality)
        target_properties = surrogate.normalize_properties(raw_properties)
        per_sample = F.smooth_l1_loss(
            predicted_properties, target_properties, beta=smooth_l1_beta, reduction="none"
        ).mean(dim=-1)
        property_loss = (4.0 * time * (1.0 - time) * per_sample).mean()
    total = flow_loss + property_weight * property_loss
    return {"loss": total, "flow_loss": flow_loss, "property_loss": property_loss}


def ddpm_training_loss(model, target_latent, condition, *, timesteps=1000, generator=None):
    batch_size = target_latent.size(0)
    time = torch.randint(
        1,
        timesteps + 1,
        (batch_size,),
        device=target_latent.device,
        generator=generator,
    )
    _, cumulative, _ = cosine_schedule(timesteps)
    alpha = cumulative.to(target_latent.device)[time].reshape(-1, 1, 1)
    noise = torch.randn(
        target_latent.shape,
        device=target_latent.device,
        dtype=target_latent.dtype,
        generator=generator,
    )
    noised = alpha.sqrt() * target_latent + (1.0 - alpha).sqrt() * noise
    return F.mse_loss(model(time, noised, condition), noise)


def cvae_training_loss(
    model,
    target_latent,
    condition,
    *,
    epoch,
    max_epochs=400,
    kl_weight=0.01,
    warmup_fraction=0.30,
    generator=None,
):
    output = model(target_latent.reshape(-1, model.formula_dim), condition, generator=generator)
    reconstruction = F.smooth_l1_loss(
        output["reconstruction"], target_latent.reshape(-1, 128), beta=0.5
    )
    warmup_epochs = max(1, round(max_epochs * warmup_fraction))
    scale = min(1.0, float(epoch) / warmup_epochs)
    kl = output["kl_per_sample"].mean()
    return {"loss": reconstruction + kl_weight * scale * kl, "reconstruction": reconstruction, "kl": kl}
