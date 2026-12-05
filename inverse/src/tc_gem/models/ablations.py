"""Table 2 backbone replacement, preserving its two role-specific tokens."""

import torch
from torch import nn

from .baselines import SinusoidalEmbedding


class BranchTransformerVelocity(nn.Module):
    """The controlled backbone ablation; different from the one-token FM-TC."""

    def __init__(self):
        super().__init__()
        width = 256
        self.solvent_latent_in = nn.Linear(96, width)
        self.salt_latent_in = nn.Linear(32, width)
        self.latent_type_emb = nn.Embedding(2, width)
        self.formula_role_emb = nn.Embedding(2, width)
        nn.init.zeros_(self.formula_role_emb.weight)
        self.cond_value_mlp = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.cond_id_emb = nn.Embedding(16, width)
        self.cond_group_emb = nn.Embedding(2, width)
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(128), nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width)
        )
        layer = nn.TransformerEncoderLayer(
            width, 8, 1024, 0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, 8, norm=nn.LayerNorm(width))
        self.solvent_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96))
        self.salt_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32))

    def forward(self, time, latent, context):
        latent = latent.reshape(-1, 128)
        tokens = torch.stack((self.solvent_latent_in(latent[:, :96]),
                              self.salt_latent_in(latent[:, 96:])), dim=1)
        tokens = tokens + self.latent_type_emb.weight[None] + self.formula_role_emb.weight[None]
        condition = self.cond_value_mlp(context.unsqueeze(-1))
        condition = condition + self.cond_id_emb.weight[None, :7]
        condition = condition + self.cond_group_emb.weight[None, :1]
        time_token = self.time_mlp(time * 1000.0).unsqueeze(1)
        sequence = self.transformer(torch.cat((time_token, condition, tokens), dim=1))
        result = torch.cat((self.solvent_out(sequence[:, -2]), self.salt_out(sequence[:, -1])), dim=-1)
        return result.unsqueeze(1)


class NoCondResMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.velocity_predictor = BranchTransformerVelocity()

    def forward(self, time, latent, context):
        return self.velocity_predictor(time, latent, context)


ABLATIONS = ("full", "no_backbone", "no_timestep", "no_endpoint")


def build_generator(method, ablation="full"):
    from .baselines import ConditionalPriorVAE, FMTC
    from .diffusion import ConditionalUNet1D
    from .tc_gem import TCGEM

    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation: {ablation}")
    if method != "tc_gem" and ablation != "full":
        raise ValueError("Table 2 ablations apply to TC-GEM only")
    if method == "tc_gem" and ablation == "no_backbone":
        return NoCondResMLP()
    return {"tc_gem": TCGEM, "fm_tc": FMTC, "ddpm_tc": ConditionalUNet1D,
            "cvae_tc": ConditionalPriorVAE}[method]()
