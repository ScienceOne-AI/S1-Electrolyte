"""Compact smooth composition encoders with a 96D solvent and 32D salt latent."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .molecular_gnn import MolecularGNN, PackedMoleculeGraphs


class _ResidualFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.net(self.norm(values))


class _GatedFormulaMixer(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float, gamma_init: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.gamma * self.net(self.norm(values))


class _IndependentTokenStack(nn.Module):
    """Parameter-matched no-attention token transform."""

    def __init__(self, dim: int, depth: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_ResidualFFN(dim, hidden_dim, dropout) for _ in range(depth)]
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            tokens = layer(tokens)
        return tokens


class _RatioAwareSetAttentionLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        temperature: float,
        smooth_attention: bool = False,
        attention_logit_cap: float = 2.0,
        attention_gamma_init: float = 0.05,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.temperature = float(temperature)
        self.smooth_attention = bool(smooth_attention)
        self.attention_logit_cap = float(attention_logit_cap)
        self.attn_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = _ResidualFFN(dim, ffn_dim, dropout)
        if self.smooth_attention:
            self.attention_gamma = nn.Parameter(
                torch.tensor(float(attention_gamma_init))
            )

    def forward(
        self,
        tokens: torch.Tensor,
        ratios: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, length, _ = tokens.shape
        normalized = self.attn_norm(tokens)
        qkv = self.qkv(normalized).reshape(
            batch_size, length, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / (math.sqrt(self.head_dim) * max(self.temperature, 1.0e-6))
        if self.smooth_attention:
            cap = max(self.attention_logit_cap, 1.0e-6)
            scores = cap * torch.tanh(scores / cap)

        key_log_ratio = ratios.clamp_min(1.0e-12).log()[:, None, None, :]
        scores = scores + key_log_ratio
        scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
        attention = torch.softmax(scores, dim=-1)
        attention = torch.nan_to_num(attention)
        context = torch.matmul(attention, value).transpose(1, 2).reshape(
            batch_size, length, self.dim
        )
        context = self.dropout(self.out(context))
        if self.smooth_attention:
            updated = tokens + torch.tanh(self.attention_gamma) * context
        else:
            updated = tokens + context
        updated = self.ffn(updated)
        updated = updated * valid.unsqueeze(-1).to(updated.dtype)

        entropy = -(attention.clamp_min(1.0e-12).log() * attention).sum(dim=-1)
        query_mask = valid[:, None, :].expand(-1, self.num_heads, -1)
        entropy_mean = entropy.masked_select(query_mask).mean()
        return updated, entropy_mean


class _RatioAwareSetAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        temperature: float,
        smooth_attention: bool = False,
        attention_logit_cap: float = 2.0,
        attention_gamma_init: float = 0.05,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                _RatioAwareSetAttentionLayer(
                    dim=dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                    temperature=temperature,
                    smooth_attention=smooth_attention,
                    attention_logit_cap=attention_logit_cap,
                    attention_gamma_init=attention_gamma_init,
                )
                for _ in range(depth)
            ]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        ratios: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        entropies = []
        for layer in self.layers:
            tokens, entropy = layer(tokens, ratios, valid)
            entropies.append(entropy)
        return tokens, torch.stack(entropies).mean()


class CSCAE128Encoder(nn.Module):
    """Composition-only compact encoder with optional ratio-aware set attention."""

    latent_dim = 128
    solvent_latent_dim = 96
    salt_latent_dim = 32

    def __init__(
        self,
        num_solvents: int,
        num_salts: int,
        variant: str = "noattn",
        hidden_dim: int = 256,
        num_gnn_layers: int = 4,
        token_depth: int = 2,
        attention_heads: int = 4,
        attention_ffn_dim: int = 512,
        noattn_ffn_dim: int = 1024,
        solvent_mixer_dim: int = 384,
        salt_mixer_dim: int = 128,
        dropout: float = 0.05,
        gamma_init: float = 0.05,
        attention_temperature: float = 1.25,
        max_solvents: int = 6,
        spectral_condition_target: float | None = None,
        smooth_attention: bool = False,
        attention_logit_cap: float = 2.0,
        attention_gamma_init: float = 0.05,
        noatt_ratio_moment_alpha: float = 0.0,
        noatt_global_moments: bool = False,
        noatt_moment_hidden_dim: int = 128,
        noatt_moment_gamma_init: float = 0.10,
        global_ratio_moments: bool = False,
        global_moment_hidden_dim: int = 128,
        global_moment_gamma_init: float = 0.25,
    ) -> None:
        super().__init__()
        normalized_variant = str(variant).strip().lower().replace("-", "_")
        aliases = {
            "no_attention": "noattn",
            "deepsets": "noattn",
            "ratio_attention": "raattn",
            "ratio_aware_attention": "raattn",
            "attention": "raattn",
        }
        self.variant = aliases.get(normalized_variant, normalized_variant)
        if self.variant not in {"noattn", "raattn"}:
            raise ValueError(f"Unsupported CSCAE variant: {variant!r}")
        self.num_solvents = int(num_solvents)
        self.num_salts = int(num_salts)
        self.hidden_dim = int(hidden_dim)
        self.max_solvents = int(max_solvents)
        self.spectral_condition_target = (
            None
            if spectral_condition_target is None
            else float(spectral_condition_target)
        )
        self.smooth_attention = bool(smooth_attention)
        self.noatt_ratio_moment_alpha = float(noatt_ratio_moment_alpha)
        self.noatt_global_moments = bool(noatt_global_moments)
        self.global_ratio_moments = bool(global_ratio_moments)

        self.molecule_gnn = MolecularGNN(hidden_dim, num_gnn_layers, dropout)
        self.solvent_base_projection = nn.Sequential(
            nn.Linear(hidden_dim, self.solvent_latent_dim, bias=False),
            nn.LayerNorm(self.solvent_latent_dim),
        )
        self.salt_base_projection = nn.Sequential(
            nn.Linear(hidden_dim, self.salt_latent_dim, bias=False),
            nn.LayerNorm(self.salt_latent_dim),
        )
        if self.variant == "raattn":
            self.solvent_context = _RatioAwareSetAttention(
                dim=hidden_dim,
                depth=token_depth,
                num_heads=attention_heads,
                ffn_dim=attention_ffn_dim,
                dropout=dropout,
                temperature=attention_temperature,
                smooth_attention=self.smooth_attention,
                attention_logit_cap=attention_logit_cap,
                attention_gamma_init=attention_gamma_init,
            )
        else:
            self.solvent_context = _IndependentTokenStack(
                dim=hidden_dim,
                depth=token_depth,
                hidden_dim=noattn_ffn_dim,
                dropout=dropout,
            )
        if self.global_ratio_moments:
            self.ratio_moment_projection = nn.Sequential(
                nn.Linear(5, global_moment_hidden_dim),
                nn.GELU(),
                nn.Linear(global_moment_hidden_dim, self.solvent_latent_dim),
                nn.LayerNorm(self.solvent_latent_dim),
            )
            self.ratio_moment_gamma = nn.Parameter(
                torch.tensor(float(global_moment_gamma_init))
            )
        elif self.variant == "noattn" and self.noatt_global_moments:
            self.noatt_moment_projection = nn.Sequential(
                nn.Linear(3, noatt_moment_hidden_dim),
                nn.GELU(),
                nn.Linear(noatt_moment_hidden_dim, self.solvent_latent_dim),
                nn.LayerNorm(self.solvent_latent_dim),
            )
            self.noatt_moment_gamma = nn.Parameter(
                torch.tensor(float(noatt_moment_gamma_init))
            )
        self.solvent_context_projection = nn.Sequential(
            nn.Linear(hidden_dim, self.solvent_latent_dim, bias=False),
            nn.LayerNorm(self.solvent_latent_dim),
        )
        self.context_gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.solvent_mixer = _GatedFormulaMixer(
            self.solvent_latent_dim, solvent_mixer_dim, dropout, gamma_init
        )
        self.salt_mixer = _GatedFormulaMixer(
            self.salt_latent_dim, salt_mixer_dim, dropout, gamma_init
        )

        self.register_buffer("latent_mean", torch.zeros(self.latent_dim))
        self.register_buffer("solvent_scale", torch.ones(()))
        self.register_buffer("salt_scale", torch.ones(()))
        self.register_buffer("stats_fitted", torch.tensor(False))

    def _condition_codebook(self, codes: torch.Tensor) -> torch.Tensor:
        """Lift only collapsed singular directions while preserving dense GNN codes."""
        if self.spectral_condition_target is None:
            return codes
        target = max(self.spectral_condition_target, 1.0)
        u, singular, vh = torch.linalg.svd(codes.float(), full_matrices=False)
        floor = singular.max() / target
        conditioned = (u * singular.clamp_min(floor).unsqueeze(0)) @ vh
        return conditioned.to(codes.dtype)

    def molecule_embeddings(self, packed: PackedMoleculeGraphs) -> torch.Tensor:
        embeddings = self.molecule_gnn(packed)
        expected = self.num_solvents + self.num_salts
        if embeddings.size(0) != expected:
            raise ValueError(f"Expected {expected} vocabulary graphs, got {embeddings.size(0)}")
        return embeddings

    def base_codebooks(
        self, packed: PackedMoleculeGraphs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        molecule_h = self.molecule_embeddings(packed)
        solvent = self._condition_codebook(
            self.solvent_base_projection(molecule_h[: self.num_solvents])
        )
        salt = self._condition_codebook(
            self.salt_base_projection(molecule_h[self.num_solvents :])
        )
        return solvent, salt

    def _solvent_slots(
        self,
        solvent_bow: torch.Tensor,
        solvent_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (solvent_bow > 0).sum(dim=-1).max().item() > self.max_solvents:
            raise ValueError(f"Formula exceeds max_solvents={self.max_solvents}")
        ratios, indices = torch.topk(solvent_bow, self.max_solvents, dim=-1)
        valid = ratios > 0
        tokens = solvent_embeddings[indices]
        tokens = tokens * valid.unsqueeze(-1).to(tokens.dtype)
        return tokens, ratios, valid

    def encode_raw(
        self,
        solvent_bow: torch.Tensor,
        salt_bow: torch.Tensor,
        packed: PackedMoleculeGraphs,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        molecule_h = self.molecule_embeddings(packed)
        solvent_h = molecule_h[: self.num_solvents]
        salt_h = molecule_h[self.num_solvents :]
        solvent_codes = self._condition_codebook(
            self.solvent_base_projection(solvent_h)
        )
        salt_codes = self._condition_codebook(self.salt_base_projection(salt_h))
        solvent_base = solvent_bow @ solvent_codes
        salt_base = salt_bow @ salt_codes

        if self.variant == "raattn":
            tokens, ratios, valid = self._solvent_slots(solvent_bow, solvent_h)
            contextual, attention_entropy = self.solvent_context(tokens, ratios, valid)
            contextual_codes = self.solvent_context_projection(contextual)
            solvent_context = (ratios.unsqueeze(-1) * contextual_codes).sum(dim=1)
            if self.smooth_attention:
                interaction = 1.0 - ratios.square().sum(dim=-1, keepdim=True)
                solvent_context = interaction.clamp_min(0.0) * solvent_context
        else:
            contextual = self.solvent_context(solvent_h)
            contextual_codes = self._condition_codebook(
                self.solvent_context_projection(contextual)
            )
            context_weights = solvent_bow
            if self.noatt_ratio_moment_alpha:
                context_weights = solvent_bow * (
                    1.0
                    + self.noatt_ratio_moment_alpha * (1.0 - solvent_bow)
                )
            solvent_context = context_weights @ contextual_codes
            attention_entropy = solvent_base.new_tensor(float("nan"))

        solvent_input = solvent_base + self.context_gamma * solvent_context
        if self.global_ratio_moments:
            moment_features = torch.stack(
                [
                    1.0 - solvent_bow.pow(power).sum(dim=-1)
                    for power in range(2, 7)
                ],
                dim=-1,
            )
            solvent_input = solvent_input + torch.tanh(
                self.ratio_moment_gamma
            ) * self.ratio_moment_projection(moment_features)
        elif self.variant == "noattn" and self.noatt_global_moments:
            moment_features = torch.stack(
                [
                    1.0 - solvent_bow.square().sum(dim=-1),
                    1.0 - solvent_bow.pow(3).sum(dim=-1),
                    1.0 - solvent_bow.pow(4).sum(dim=-1),
                ],
                dim=-1,
            )
            solvent_input = solvent_input + torch.tanh(
                self.noatt_moment_gamma
            ) * self.noatt_moment_projection(moment_features)
        solvent_raw = self.solvent_mixer(solvent_input)
        salt_raw = self.salt_mixer(salt_base)
        latent = torch.cat((solvent_raw, salt_raw), dim=-1)
        if not return_diagnostics:
            return latent
        diagnostics = {
            "attention_entropy": attention_entropy,
            "context_gamma": self.context_gamma.detach(),
            "solvent_mixer_gamma": self.solvent_mixer.gamma.detach(),
            "salt_mixer_gamma": self.salt_mixer.gamma.detach(),
            "solvent_base_norm": solvent_base.detach().norm(dim=-1).mean(),
            "solvent_context_norm": solvent_context.detach().norm(dim=-1).mean(),
        }
        if self.global_ratio_moments:
            diagnostics["ratio_moment_gamma"] = self.ratio_moment_gamma.detach()
        elif self.variant == "noattn" and self.noatt_global_moments:
            diagnostics["noatt_moment_gamma"] = self.noatt_moment_gamma.detach()
        return latent, diagnostics

    def fit_stats(self, raw_latent: torch.Tensor, scale_floor: float = 1.0e-4) -> None:
        mean = raw_latent.mean(dim=0)
        centered = raw_latent - mean
        solvent_scale = centered[:, : self.solvent_latent_dim].square().mean().sqrt()
        salt_scale = centered[:, self.solvent_latent_dim :].square().mean().sqrt()
        self.latent_mean.copy_(mean)
        self.solvent_scale.copy_(solvent_scale.clamp_min(float(scale_floor)))
        self.salt_scale.copy_(salt_scale.clamp_min(float(scale_floor)))
        self.stats_fitted.fill_(True)

    def standardize(self, raw_latent: torch.Tensor) -> torch.Tensor:
        centered = raw_latent - self.latent_mean
        solvent = centered[:, : self.solvent_latent_dim] / self.solvent_scale
        salt = centered[:, self.solvent_latent_dim :] / self.salt_scale
        return torch.cat((solvent, salt), dim=-1)

    def destandardize(self, latent: torch.Tensor) -> torch.Tensor:
        solvent = latent[:, : self.solvent_latent_dim] * self.solvent_scale
        salt = latent[:, self.solvent_latent_dim :] * self.salt_scale
        return torch.cat((solvent, salt), dim=-1) + self.latent_mean

    def encode(
        self,
        solvent_bow: torch.Tensor,
        salt_bow: torch.Tensor,
        packed: PackedMoleculeGraphs,
    ) -> torch.Tensor:
        if not bool(self.stats_fitted.item()):
            raise RuntimeError("Latent standardization statistics have not been fitted")
        return self.standardize(self.encode_raw(solvent_bow, salt_bow, packed))

    def parameter_audit(self) -> dict[str, Any]:
        names = [name for name, _ in self.named_parameters()]
        return {
            "variant": self.variant,
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "molecule_identity_parameter_names": [
                name for name in names if "molecule_id" in name or "identity" in name
            ],
        }


class CSCAEEncoderTrainingHead(nn.Module):
    """Temporary composition head used only while fitting the compact encoder."""

    def __init__(
        self,
        num_solvents: int,
        num_salts: int,
        max_solvents: int = 6,
        solvent_hidden_dim: int = 384,
        salt_hidden_dim: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.solvent = nn.Sequential(
            nn.LayerNorm(96),
            nn.Linear(96, solvent_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(solvent_hidden_dim, solvent_hidden_dim),
            nn.GELU(),
        )
        self.salt = nn.Sequential(
            nn.LayerNorm(32),
            nn.Linear(32, salt_hidden_dim),
            nn.GELU(),
            nn.Linear(salt_hidden_dim, salt_hidden_dim),
            nn.GELU(),
        )
        self.ratio = nn.Linear(solvent_hidden_dim, num_solvents)
        self.presence = nn.Linear(solvent_hidden_dim, num_solvents)
        self.count = nn.Linear(solvent_hidden_dim, max_solvents)
        self.salt_class = nn.Linear(salt_hidden_dim, num_salts)

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        solvent_h = self.solvent(latent[:, :96])
        salt_h = self.salt(latent[:, 96:])
        return {
            "solvent_ratio_logits": self.ratio(solvent_h),
            "solvent_presence_logits": self.presence(solvent_h),
            "solvent_count_logits": self.count(solvent_h),
            "salt_logits": self.salt_class(salt_h),
        }


def codebook_condition_loss(
    codes: torch.Tensor,
    target_condition: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = F.normalize(codes, dim=-1)
    singular = torch.linalg.svdvals(normalized.float())
    condition = singular.max() / singular.min().clamp_min(1.0e-8)
    penalty = F.relu(torch.log(condition / float(target_condition))).square()
    return penalty.to(codes.dtype), condition.detach()
