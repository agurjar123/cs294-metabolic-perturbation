"""Simplest conditional velocity network: concatenate everything, run an MLP.

v = MLP(concat[x_t, t_emb(t), m_ctrl, b_ctrl, proj(gene_emb)])
"""

import math

import torch
import torch.nn as nn
from torch import Tensor


def sinusoidal_embedding(t: Tensor, dim: int, scale: float = 1000.0) -> Tensor:
    """t: (B,) in [0, 1] -> (B, dim). t is scaled up so the features vary across [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = scale * t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class VelocityMLP(nn.Module):
    """Predicts the velocity of the noisy perturbed metabolic latent.

    Shapes (B = batch):
        x_t       (B, m_dim)     noisy perturbed metabolic latent
        t         (B,)           flow time in [0, 1]; 0 = noise, 1 = data
        m_ctrl    (B, m_dim)     control cell metabolic latent
        b_ctrl    (B, b_dim)     control cell background latent (ignored if b_dim == 0)
        gene_emb  (B, gene_dim)  embedding of the perturbed gene
        returns   (B, m_dim)     velocity

    Set b_dim=0 for the "metabolic latent only" conditioning ablation.
    """

    def __init__(
        self,
        m_dim: int,
        b_dim: int,
        gene_dim: int,
        hidden_dim: int = 512,
        depth: int = 4,
        gene_proj_dim: int = 64,
        time_dim: int = 64,
    ) -> None:
        super().__init__()
        self.b_dim = b_dim
        self.time_dim = time_dim
        # Gene embeddings (ESM-C, GenePT) are much wider than the latents; shrink them first.
        self.gene_proj = nn.Linear(gene_dim, gene_proj_dim)

        in_dim = m_dim + time_dim + m_dim + b_dim + gene_proj_dim
        layers: list[nn.Module] = []
        for i in range(depth):
            layers += [nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim), nn.SiLU()]
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(hidden_dim, m_dim)
        nn.init.zeros_(self.out.weight)  # start by predicting zero velocity
        nn.init.zeros_(self.out.bias)

    def forward(
        self, x_t: Tensor, t: Tensor, m_ctrl: Tensor, b_ctrl: Tensor | None, gene_emb: Tensor
    ) -> Tensor:
        parts = [x_t, sinusoidal_embedding(t, self.time_dim), m_ctrl]
        if self.b_dim > 0:
            parts.append(b_ctrl)
        parts.append(self.gene_proj(gene_emb))
        return self.out(self.net(torch.cat(parts, dim=-1)))
