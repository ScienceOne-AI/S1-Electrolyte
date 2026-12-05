"""Conditional one-dimensional U-Net and the final 1,000-step DDPM sampler."""

from __future__ import annotations

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.fn(values)


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.normalize(values, dim=1) * self.g * math.sqrt(values.shape[1])


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn
        self.norm = RMSNorm(dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.fn(self.norm(values))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequencies = torch.exp(
            torch.arange(half, device=values.device)
            * (-math.log(self.theta) / (half - 1))
        )
        angles = values[:, None] * frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class Block(nn.Module):
    def __init__(self, dim: int, output_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Conv1d(dim, output_dim, 3, padding=1)
        self.norm = RMSNorm(output_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor, scale_shift=None) -> torch.Tensor:
        values = self.norm(self.proj(values))
        if scale_shift is not None:
            scale, shift = scale_shift
            values = values * (scale + 1.0) + shift
        return self.dropout(self.act(values))


class ResnetBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        output_dim: int,
        *,
        time_emb_dim: int,
        context_emb_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(), nn.Linear(time_emb_dim + context_emb_dim, output_dim * 2)
        )
        self.block1 = Block(dim, output_dim, dropout)
        self.block2 = Block(output_dim, output_dim)
        self.res_conv = (
            nn.Conv1d(dim, output_dim, 1) if dim != output_dim else nn.Identity()
        )

    def forward(self, values, time_embedding, context_embedding):
        modulation = self.mlp(torch.cat((time_embedding, context_embedding), dim=-1))
        scale_shift = modulation.unsqueeze(-1).chunk(2, dim=1)
        hidden = self.block1(values, scale_shift)
        hidden = self.block2(hidden)
        return hidden + self.res_conv(values)


class LinearAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32) -> None:
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden = heads * dim_head
        self.to_qkv = nn.Conv1d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv1d(hidden, dim, 1), RMSNorm(dim))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, length = values.shape
        query, key, value = self.to_qkv(values).chunk(3, dim=1)

        def split(tensor):
            return tensor.reshape(batch, self.heads, -1, length)

        query, key, value = map(split, (query, key, value))
        query = query.softmax(dim=-2) * self.scale
        key = key.softmax(dim=-1)
        context = torch.einsum("bhdn,bhen->bhde", key, value)
        output = torch.einsum("bhde,bhdn->bhen", context, query)
        return self.to_out(output.reshape(batch, -1, length))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32) -> None:
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        self.dim_head = dim_head
        hidden = heads * dim_head
        self.to_qkv = nn.Conv1d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Conv1d(hidden, dim, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, length = values.shape
        query, key, value = self.to_qkv(values).chunk(3, dim=1)
        query = query.reshape(batch, self.heads, self.dim_head, length) * self.scale
        key = key.reshape(batch, self.heads, self.dim_head, length)
        value = value.reshape(batch, self.heads, self.dim_head, length)
        weights = torch.einsum("bhdi,bhdj->bhij", query, key).softmax(dim=-1)
        output = torch.einsum("bhij,bhdj->bhid", weights, value)
        output = output.permute(0, 1, 3, 2).reshape(batch, -1, length)
        return self.to_out(output)


def _downsample(dim: int, output_dim: int) -> nn.Module:
    return nn.Conv1d(dim, output_dim, 4, 2, 1)


def _upsample(dim: int, output_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv1d(dim, output_dim, 3, padding=1),
    )


class ConditionalUNet1D(nn.Module):
    """The exact DDPM-TC U-Net architecture used in the final comparisons."""

    def __init__(
        self,
        dim: int = 64,
        condition_dim: int = 7,
        dim_mults=(1, 2, 4, 8),
        channels: int = 1,
        dropout: float = 0.0,
        attention_dim_head: int = 16,
        attention_heads: int = 4,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.channels = channels
        init_dim = dim
        self.init_conv = nn.Conv1d(channels, init_dim, 7, padding=3)
        dimensions = [init_dim, *(dim * multiplier for multiplier in dim_mults)]
        pairs = list(zip(dimensions[:-1], dimensions[1:]))
        time_dim = dim * 4
        condition_embedding_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim, theta),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(condition_dim, condition_embedding_dim),
            nn.GELU(),
            nn.Linear(condition_embedding_dim, condition_embedding_dim),
        )
        block = partial(
            ResnetBlock,
            time_emb_dim=time_dim,
            context_emb_dim=condition_embedding_dim,
            dropout=dropout,
        )
        self.downs = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(pairs):
            final = index == len(pairs) - 1
            self.downs.append(
                nn.ModuleList(
                    (
                        block(dim_in, dim_in),
                        block(dim_in, dim_in),
                        Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                        nn.Conv1d(dim_in, dim_out, 3, padding=1)
                        if final
                        else _downsample(dim_in, dim_out),
                    )
                )
            )
        middle_dim = dimensions[-1]
        self.mid_block1 = block(middle_dim, middle_dim)
        self.mid_attn = Residual(
            PreNorm(
                middle_dim,
                Attention(middle_dim, heads=attention_heads, dim_head=attention_dim_head),
            )
        )
        self.mid_block2 = block(middle_dim, middle_dim)
        self.ups = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(reversed(pairs)):
            final = index == len(pairs) - 1
            self.ups.append(
                nn.ModuleList(
                    (
                        block(dim_out + dim_in, dim_out),
                        block(dim_out + dim_in, dim_out),
                        Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                        nn.Conv1d(dim_out, dim_in, 3, padding=1)
                        if final
                        else _upsample(dim_out, dim_in),
                    )
                )
            )
        self.final_res_block = block(init_dim * 2, init_dim)
        self.final_conv = nn.Conv1d(init_dim, channels, 1)

    def forward(self, time, latent, context):
        values = self.init_conv(latent)
        residual = values.clone()
        time_embedding = self.time_mlp(time)
        context_embedding = self.cond_mlp(context)
        skips = []
        for block1, block2, attention, downsample in self.downs:
            values = block1(values, time_embedding, context_embedding)
            skips.append(values)
            values = attention(block2(values, time_embedding, context_embedding))
            skips.append(values)
            values = downsample(values)
        values = self.mid_block1(values, time_embedding, context_embedding)
        values = self.mid_attn(values)
        values = self.mid_block2(values, time_embedding, context_embedding)
        for block1, block2, attention, upsample in self.ups:
            values = block1(
                torch.cat((values, skips.pop()), dim=1),
                time_embedding,
                context_embedding,
            )
            values = block2(
                torch.cat((values, skips.pop()), dim=1),
                time_embedding,
                context_embedding,
            )
            values = upsample(attention(values))
        values = self.final_res_block(
            torch.cat((values, residual), dim=1), time_embedding, context_embedding
        )
        return self.final_conv(values)


def cosine_schedule(timesteps: int = 1000, offset: float = 0.008):
    points = torch.linspace(0, timesteps, timesteps + 1)
    cumulative = torch.cos(
        ((points / timesteps) + offset) / (1.0 + offset) * math.pi * 0.5
    ).square()
    cumulative = cumulative / cumulative[0]
    betas = (1.0 - cumulative[1:] / cumulative[:-1]).clamp(0.0001, 0.9999)
    betas = torch.cat((torch.zeros(1), betas))
    alphas = 1.0 - betas
    cumulative = torch.cumprod(alphas, dim=0)
    posterior_sigma = torch.zeros_like(betas)
    posterior_sigma[1:] = torch.sqrt(
        betas[1:] * (1.0 - cumulative[:-1]) / (1.0 - cumulative[1:])
    )
    return alphas, cumulative, posterior_sigma


@torch.no_grad()
def ddpm_sample(
    model,
    condition,
    *,
    num_candidates=50,
    steps=1000,
    seed=0,
    device=None,
):
    if steps != 1000:
        raise ValueError("the reported DDPM-TC model uses exactly 1,000 steps")
    device = device or next(model.parameters()).device
    condition = condition.to(device).repeat_interleave(num_candidates, dim=0)
    generator = torch.Generator(device=device).manual_seed(seed)
    latent = torch.randn(
        (condition.size(0), 1, 128), device=device, generator=generator
    )
    alphas, cumulative, sigmas = (
        item.to(device) for item in cosine_schedule(steps)
    )
    for step in range(steps, 0, -1):
        time = torch.full((latent.size(0),), step, dtype=torch.long, device=device)
        predicted_noise = model(time, latent, condition)
        mean = (
            latent
            - (1.0 - alphas[step])
            / torch.sqrt(1.0 - cumulative[step])
            * predicted_noise
        ) / torch.sqrt(alphas[step])
        if step > 1:
            noise = torch.randn(latent.shape, device=device, generator=generator)
            latent = mean + sigmas[step] * noise
        else:
            latent = mean
    return latent
