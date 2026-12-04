"""Conditional flow matching: training loss and sampler.

Convention (must match between loss and sampler):
    t = 0 is noise, t = 1 is data
    x_t = (1 - t) * noise + t * data
    target velocity = data - noise

Works with any velocity network called as model(x_t, t, m_ctrl, b_ctrl, gene_emb).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def flow_matching_loss(
    model: nn.Module, m_pert: Tensor, m_ctrl: Tensor, b_ctrl: Tensor | None, gene_emb: Tensor
) -> Tensor:
    """MSE between predicted and true velocity at a random time. m_pert is the data sample."""
    t = torch.rand(m_pert.shape[0], device=m_pert.device)
    noise = torch.randn_like(m_pert)
    x_t = (1 - t[:, None]) * noise + t[:, None] * m_pert
    v_pred = model(x_t, t, m_ctrl, b_ctrl, gene_emb)
    return F.mse_loss(v_pred, m_pert - noise)


@torch.no_grad()
def sample(
    model: nn.Module,
    m_ctrl: Tensor,
    b_ctrl: Tensor | None,
    gene_emb: Tensor,
    num_steps: int = 50,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Generate perturbed metabolic latents by Euler-integrating from noise (t=0) to data (t=1)."""
    x = torch.randn(m_ctrl.shape, device=m_ctrl.device, generator=generator)
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((x.shape[0],), i * dt, device=x.device)
        x = x + dt * model(x, t, m_ctrl, b_ctrl, gene_emb)
    return x
