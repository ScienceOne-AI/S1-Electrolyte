"""Frozen latent property surrogate used only by the TC-GEM training loss."""

from __future__ import annotations

import torch
from torch import nn


PROPERTY_TRANSFORMS = ("identity", "log1p", "log1p", "log10", "log1p")


class ResidualMLPBlock(nn.Module):
    def __init__(self, width: int, expansion: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(
            nn.Linear(width, width * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * expansion, width),
            nn.Dropout(dropout),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.net(self.norm(values))


class LatentPropertySurrogate(nn.Module):
    def __init__(
        self,
        latent_dim: int = 128,
        tc_dim: int = 2,
        output_dim: int = 5,
        width: int = 384,
        depth: int = 4,
        expansion: int = 2,
        dropout: float = 0.05,
        tc_mean=None,
        tc_std=None,
        property_mean=None,
        property_std=None,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.tc_dim = int(tc_dim)
        self.output_dim = int(output_dim)
        self.input = nn.Sequential(nn.Linear(latent_dim + tc_dim, width), nn.SiLU())
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(width, expansion, dropout) for _ in range(depth)]
        )
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, output_dim)
        self.register_buffer("tc_mean", self._stat(tc_mean, tc_dim, 0.0))
        self.register_buffer("tc_std", self._stat(tc_std, tc_dim, 1.0))
        self.register_buffer("property_mean", self._stat(property_mean, output_dim, 0.0))
        self.register_buffer("property_std", self._stat(property_std, output_dim, 1.0))

    @staticmethod
    def _stat(value, size: int, default: float) -> torch.Tensor:
        if value is None:
            return torch.full((size,), default, dtype=torch.float32)
        result = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
        if result.numel() != size:
            raise ValueError(f"expected {size} normalization values")
        return result

    @staticmethod
    def transform_properties(properties: torch.Tensor) -> torch.Tensor:
        transformed = []
        for index, transform_name in enumerate(PROPERTY_TRANSFORMS):
            value = properties[:, index]
            if transform_name == "log1p":
                value = value.clamp_min(0.0).log1p()
            elif transform_name == "log10":
                value = value.clamp_min(1.0e-30).log10()
            transformed.append(value)
        return torch.stack(transformed, dim=-1)

    def normalize_properties(self, properties: torch.Tensor) -> torch.Tensor:
        return (self.transform_properties(properties) - self.property_mean) / self.property_std

    def forward(self, latent: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        latent = latent.reshape(-1, self.latent_dim)
        tc = tc.reshape(-1, self.tc_dim)
        hidden = self.input(torch.cat((latent, (tc - self.tc_mean) / self.tc_std), dim=-1))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.output_norm(hidden))
