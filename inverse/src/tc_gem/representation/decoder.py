"""Direct sparse composition decoder for the compact 128D CSCAE latent."""

from __future__ import annotations

import torch
from torch import nn


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.net(self.norm(values))


class _DecoderTrunk(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        residual_hidden_dim: int,
        depth: int,
        dropout: float,
        input_mode: str = "pre_layernorm",
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.input_mode = str(input_mode)
        if self.input_mode == "pre_layernorm":
            self.input = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_dim),
                nn.SiLU(),
            )
        elif self.input_mode == "none":
            self.input = nn.Sequential(
                nn.Identity(),
                nn.Linear(input_dim, hidden_dim),
                nn.SiLU(),
            )
        elif self.input_mode == "post_linear_layernorm":
            self.input = nn.Sequential(
                nn.Identity(),
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
        elif self.input_mode == "pre_layernorm_plus_raw_stats":
            self.input = nn.ModuleDict(
                {
                    "norm": nn.LayerNorm(input_dim),
                    "projection": nn.Linear(input_dim + 3, hidden_dim),
                    "activation": nn.SiLU(),
                }
            )
        else:
            raise ValueError(f"Unsupported decoder input_mode: {input_mode!r}")
        self.blocks = nn.ModuleList(
            [_ResidualBlock(hidden_dim, residual_hidden_dim, dropout) for _ in range(depth)]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "pre_layernorm_plus_raw_stats":
            normalized = self.input["norm"](values)
            stats = torch.stack(
                (
                    values.norm(dim=-1) / (self.input_dim**0.5),
                    values.mean(dim=-1),
                    values.std(dim=-1, unbiased=False),
                ),
                dim=-1,
            )
            normalized = torch.cat((normalized, stats), dim=-1)
            values = self.input["activation"](self.input["projection"](normalized))
        else:
            values = self.input(values)
        for block in self.blocks:
            values = block(values)
        return self.output_norm(values)


class CSCAE128DirectBowDecoder(nn.Module):
    def __init__(
        self,
        formula_emb_dim: int = 128,
        solvent_latent_dim: int = 96,
        salt_latent_dim: int = 32,
        num_solvents: int = 67,
        num_salts: int = 9,
        max_solvents: int = 6,
        solvent_hidden_dim: int = 512,
        salt_hidden_dim: int = 256,
        solvent_residual_dim: int = 1024,
        salt_residual_dim: int = 512,
        solvent_depth: int = 4,
        salt_depth: int = 2,
        dropout: float = 0.05,
        solvent_input_mode: str = "pre_layernorm",
        salt_input_mode: str = "pre_layernorm",
    ) -> None:
        super().__init__()
        if formula_emb_dim != solvent_latent_dim + salt_latent_dim:
            raise ValueError("formula_emb_dim must equal solvent_latent_dim + salt_latent_dim")
        self.formula_emb_dim = int(formula_emb_dim)
        self.solvent_latent_dim = int(solvent_latent_dim)
        self.salt_latent_dim = int(salt_latent_dim)
        self.num_solvents = int(num_solvents)
        self.num_salts = int(num_salts)
        self.max_solvents = int(max_solvents)
        self.solvent_trunk = _DecoderTrunk(
            solvent_latent_dim,
            solvent_hidden_dim,
            solvent_residual_dim,
            solvent_depth,
            dropout,
            solvent_input_mode,
        )
        self.salt_trunk = _DecoderTrunk(
            salt_latent_dim,
            salt_hidden_dim,
            salt_residual_dim,
            salt_depth,
            dropout,
            salt_input_mode,
        )
        self.solvent_ratio_head = nn.Linear(solvent_hidden_dim, num_solvents)
        self.solvent_presence_head = nn.Linear(solvent_hidden_dim, num_solvents)
        self.solvent_count_head = nn.Linear(solvent_hidden_dim, max_solvents)
        self.salt_head = nn.Linear(salt_hidden_dim, num_salts)

    def load_ckpt(self, ckpt_path: str) -> None:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.load_state_dict(state_dict)

    def logits(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        latent = latent.reshape(-1, self.formula_emb_dim)
        solvent_h = self.solvent_trunk(latent[:, : self.solvent_latent_dim])
        salt_h = self.salt_trunk(latent[:, self.solvent_latent_dim :])
        return {
            "solvent_ratio_logits": self.solvent_ratio_head(solvent_h),
            "solvent_presence_logits": self.solvent_presence_head(solvent_h),
            "solvent_count_logits": self.solvent_count_head(solvent_h),
            "salt_logits": self.salt_head(salt_h),
        }

    @staticmethod
    def topk_mask(scores: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(scores, dim=-1, descending=True)
        ranks = torch.empty_like(order)
        positions = torch.arange(scores.size(1), device=scores.device).expand_as(order)
        ranks.scatter_(1, order, positions)
        return ranks < counts.unsqueeze(-1)

    def predict(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        output = self.logits(latent)
        counts = output["solvent_count_logits"].argmax(dim=-1) + 1
        support = self.topk_mask(output["solvent_presence_logits"], counts)
        masked_ratio = output["solvent_ratio_logits"].masked_fill(~support, -torch.inf)
        solvent = torch.softmax(masked_ratio, dim=-1)
        salt_index = output["salt_logits"].argmax(dim=-1)
        salt = torch.nn.functional.one_hot(salt_index, self.num_salts).to(solvent.dtype)
        return {
            "bow_vec": torch.cat((solvent, salt), dim=-1),
            "solvent_count": counts,
            "solvent_support": support,
            "salt_index": salt_index,
        }

    def soft_bow(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        output = self.logits(latent)
        presence = torch.sigmoid(output["solvent_presence_logits"])
        ratio = torch.softmax(output["solvent_ratio_logits"], dim=-1)
        solvent = presence * ratio
        solvent = solvent / solvent.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        salt = torch.softmax(output["salt_logits"], dim=-1)
        output["bow_vec"] = torch.cat((solvent, salt), dim=-1)
        return output
