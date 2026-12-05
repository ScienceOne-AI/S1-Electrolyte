"""Final condition-modulated residual velocity network used by TC-GEM."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 128, theta: float = 10000.0) -> None:
        super().__init__()
        if dim < 4 or dim % 2:
            raise ValueError("time embedding dimension must be even and at least 4")
        self.dim = int(dim)
        self.theta = float(theta)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(self.theta)
            * torch.arange(half, device=time.device, dtype=time.dtype)
            / (half - 1)
        )
        angles = time.reshape(-1, 1) * frequencies.reshape(1, -1)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class ConditionalFiLMResidualBlock(nn.Module):
    def __init__(
        self,
        width: int = 384,
        expansion: int = 2,
        condition_hidden_dim: int = 192,
        dropout: float = 0.05,
        residual_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        hidden = int(width * expansion)
        self.norm = nn.LayerNorm(width)
        self.film = nn.Sequential(
            nn.Linear(width, condition_hidden_dim),
            nn.SiLU(),
            nn.Linear(condition_hidden_dim, 2 * width),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

    def forward(self, hidden: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(condition).chunk(2, dim=-1)
        values = self.norm(hidden) * (1.0 + scale) + shift
        return hidden + self.residual_scale * self.mlp(values)


class TCGEMVelocity(nn.Module):
    """Eight-block Cond-ResMLP with a 96D/32D role-preserving interface."""

    def __init__(
        self,
        formula_dim: int = 128,
        solvent_dim: int = 96,
        salt_dim: int = 32,
        solvent_hidden_dim: int = 288,
        salt_hidden_dim: int = 96,
        width: int = 384,
        depth: int = 8,
        expansion: int = 2,
        condition_dim: int = 7,
        time_embedding_dim: int = 128,
        condition_hidden_dim: int = 192,
        dropout: float = 0.05,
        residual_scale_init: float = 0.1,
        time_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        if formula_dim != solvent_dim + salt_dim:
            raise ValueError("formula_dim must equal solvent_dim + salt_dim")
        if solvent_hidden_dim + salt_hidden_dim != width:
            raise ValueError("branch hidden dimensions must sum to width")
        self.formula_dim = int(formula_dim)
        self.solvent_dim = int(solvent_dim)
        self.salt_dim = int(salt_dim)
        self.condition_dim = int(condition_dim)
        self.time_scale = float(time_scale)
        self.solvent_input = nn.Linear(solvent_dim, solvent_hidden_dim)
        self.salt_input = nn.Linear(salt_dim, salt_hidden_dim)
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        self.condition_mlp = nn.Sequential(
            nn.Linear(time_embedding_dim + condition_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(
            [
                ConditionalFiLMResidualBlock(
                    width,
                    expansion,
                    condition_hidden_dim,
                    dropout,
                    residual_scale_init,
                )
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.LayerNorm(width)
        self.solvent_head = nn.Linear(width, solvent_dim)
        self.salt_head = nn.Linear(width, salt_dim)

    def forward(
        self,
        time: torch.Tensor,
        latent: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        latent = latent.reshape(-1, self.formula_dim)
        context = context.reshape(-1, self.condition_dim)
        if latent.size(0) != context.size(0):
            raise ValueError("latent and context batch sizes must match")
        solvent = self.solvent_input(latent[:, : self.solvent_dim])
        salt = self.salt_input(latent[:, self.solvent_dim :])
        hidden = torch.cat((solvent, salt), dim=-1)
        condition = self.condition_mlp(
            torch.cat((self.time_embedding(time * self.time_scale), context), dim=-1)
        )
        for block in self.blocks:
            hidden = block(hidden, condition)
        hidden = self.output_norm(hidden)
        velocity = torch.cat(
            (self.solvent_head(hidden), self.salt_head(hidden)), dim=-1
        )
        return velocity.reshape(-1, 1, self.formula_dim)


class TCGEM(nn.Module):
    """Checkpoint-compatible container for the final velocity network."""

    def __init__(self, **velocity_kwargs) -> None:
        super().__init__()
        self.velocity_predictor = TCGEMVelocity(**velocity_kwargs)

    def forward(
        self,
        time: torch.Tensor,
        latent: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        return self.velocity_predictor(time, latent, context)
