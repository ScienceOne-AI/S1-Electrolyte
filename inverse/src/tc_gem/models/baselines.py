"""Final cVAE-TC and FM-TC baselines used in the paper."""

from __future__ import annotations

import math

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, dropout: float) -> None:
        super().__init__()
        layers = []
        for _ in range(depth):
            layers.extend((nn.Linear(input_dim, width), nn.SiLU(), nn.Dropout(dropout)))
            input_dim = width
        self.net = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class ConditionalPriorVAE(nn.Module):
    def __init__(
        self,
        formula_dim: int = 128,
        condition_dim: int = 7,
        stochastic_dim: int = 64,
        width: int = 384,
        depth: int = 2,
        dropout: float = 0.05,
        min_logvar: float = -12.0,
        max_logvar: float = 8.0,
    ) -> None:
        super().__init__()
        self.formula_dim = formula_dim
        self.condition_dim = condition_dim
        self.stochastic_dim = stochastic_dim
        self.min_logvar = min_logvar
        self.max_logvar = max_logvar
        self.posterior = MLP(formula_dim + condition_dim, width, depth, dropout)
        self.posterior_mean = nn.Linear(width, stochastic_dim)
        self.posterior_logvar = nn.Linear(width, stochastic_dim)
        self.conditional_prior = MLP(condition_dim, width, depth, dropout)
        self.prior_mean = nn.Linear(width, stochastic_dim)
        self.prior_logvar = nn.Linear(width, stochastic_dim)
        self.decoder = MLP(stochastic_dim + condition_dim, width, depth, dropout)
        self.decoder_output = nn.Linear(width, formula_dim)

    def encode_posterior(self, latent, condition):
        hidden = self.posterior(torch.cat((latent, condition), dim=-1))
        return self.posterior_mean(hidden), self.posterior_logvar(hidden).clamp(
            self.min_logvar, self.max_logvar
        )

    def encode_prior(self, condition):
        hidden = self.conditional_prior(condition)
        return self.prior_mean(hidden), self.prior_logvar(hidden).clamp(
            self.min_logvar, self.max_logvar
        )

    def decode(self, stochastic, condition):
        return self.decoder_output(self.decoder(torch.cat((stochastic, condition), dim=-1)))

    @staticmethod
    def reparameterize(mean, logvar, generator=None):
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        return mean + torch.exp(0.5 * logvar) * noise

    def forward(self, latent, condition, generator=None):
        posterior_mean, posterior_logvar = self.encode_posterior(latent, condition)
        prior_mean, prior_logvar = self.encode_prior(condition)
        stochastic = self.reparameterize(posterior_mean, posterior_logvar, generator)
        reconstruction = self.decode(stochastic, condition)
        kl = 0.5 * (
            prior_logvar
            - posterior_logvar
            + (torch.exp(posterior_logvar) + (posterior_mean - prior_mean).square())
            / torch.exp(prior_logvar)
            - 1.0
        ).sum(dim=-1)
        return {"reconstruction": reconstruction, "kl_per_sample": kl}

    @torch.no_grad()
    def sample_prior(self, condition, generator=None):
        mean, logvar = self.encode_prior(condition)
        return self.decode(self.reparameterize(mean, logvar, generator), condition)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(self.theta) / (half - 1)
        frequencies = torch.exp(torch.arange(half, device=values.device) * -scale)
        return torch.cat((torch.sin(values[:, None] * frequencies), torch.cos(values[:, None] * frequencies)), dim=-1)


class ConditionalTransformerVelocity(nn.Module):
    """FM-TC: one 128D formula token plus time and seven condition tokens."""

    def __init__(
        self,
        formula_dim: int = 128,
        condition_dim: int = 7,
        model_dim: int = 256,
        depth: int = 8,
        heads: int = 8,
        mlp_dim: int = 1024,
        dropout: float = 0.05,
        time_embedding_dim: int = 128,
        time_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        self.formula_dim = formula_dim
        self.condition_dim = condition_dim
        self.time_scale = time_scale
        self.latent_in = nn.Linear(formula_dim, model_dim)
        self.latent_type_emb = nn.Embedding(1, model_dim)
        self.cond_value_mlp = nn.Sequential(
            nn.Linear(1, model_dim), nn.SiLU(), nn.Linear(model_dim, model_dim)
        )
        self.cond_id_emb = nn.Embedding(16, model_dim)
        self.cond_group_emb = nn.Embedding(2, model_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_embedding_dim),
            nn.Linear(time_embedding_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
        )
        layer = nn.TransformerEncoderLayer(
            model_dim,
            heads,
            mlp_dim,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(model_dim))
        self.out = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, formula_dim))

    def forward(self, time, latent, context):
        latent = latent.reshape(-1, self.formula_dim)
        formula_token = self.latent_in(latent).unsqueeze(1) + self.latent_type_emb.weight[:1]
        condition = self.cond_value_mlp(context.unsqueeze(-1))
        condition = condition + self.cond_id_emb.weight[: self.condition_dim]
        condition = condition + self.cond_group_emb.weight[0].reshape(1, 1, -1)
        time_token = self.time_mlp(time * self.time_scale).unsqueeze(1)
        sequence = self.transformer(torch.cat((time_token, condition, formula_token), dim=1))
        return self.out(sequence[:, -1]).reshape(-1, 1, self.formula_dim)


class FMTC(nn.Module):
    """Checkpoint-compatible container for the final FM-TC baseline."""

    def __init__(self, **velocity_kwargs) -> None:
        super().__init__()
        self.velocity_predictor = ConditionalTransformerVelocity(**velocity_kwargs)

    def forward(self, time, latent, context):
        return self.velocity_predictor(time, latent, context)
