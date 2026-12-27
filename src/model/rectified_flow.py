"""Phase 0 action slot: standard Rectified Flow in standardized action space.

Role split (evan/Gemini red line, 2026-12-26):
  * Thinking positions run the experimental loop residual update
    (add/replace/gated/mix x pre/post/reset) inside LoopBlock.
  * The action slot is a plain Rectified Flow velocity model:
        eps ~ N(0, I),  x_t = (1-t) * eps + t * a,  t ~ U[0,1]
        target velocity  v* = a - eps   (standardized action space)
        loss = MSE(v_pred, v*.detach())
    `a` is the standardized action (train-split mean/std). The target is
    fully detached and NEVER passes through any learnable projection.
  * Loop rounds are COMPUTE iterations of the velocity network. They are
    NOT flow-matching integration steps. RF integration happens only at
    sampling time: Euler steps over t, each step = one full loop forward.
    In particular the `replace` residual update is not an ODE integrator
    and must not be described as one.
  * The only learnable maps touching the slot are on the PREDICTION side:
    x_t embedding (action_dim -> dim), time embedding MLP, and the
    velocity readout (dim -> action_dim). Zeroing any of them gives
    loss = E||v*||^2 / action_dim = O(1), never 0. No collapse path.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as TF


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t [B,1] in [0,1] -> [B,dim] sinusoidal embedding."""
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(half - 1, 1)))
    args = t.float() * 1000.0 * freqs.unsqueeze(0)
    emb = torch.cat([args.sin(), args.cos()], dim=1)
    if emb.shape[1] < dim:
        emb = TF.pad(emb, (0, dim - emb.shape[1]))
    return emb.to(t.dtype)


class RectifiedFlowSlot(nn.Module):
    """Velocity model head/embedding for the action slot token."""

    def __init__(self, dim: int, action_dim: int):
        super().__init__()
        self.dim, self.action_dim = dim, action_dim
        self.x_embed = nn.Linear(action_dim, dim)       # prediction side
        self.time_mlp = nn.Sequential(                  # prediction side
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.velocity_readout = nn.Linear(dim, action_dim)  # prediction side

    def slot_token(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x_t [B,action_dim], t [B,1] -> slot token [B,dim]."""
        return self.x_embed(x_t) + self.time_mlp(sinusoidal(t, self.dim))

    def velocity(self, slot_h: torch.Tensor) -> torch.Tensor:
        """Slot residual [B,dim] -> predicted velocity [B,action_dim]."""
        return self.velocity_readout(slot_h)

    @staticmethod
    def make_target(action: torch.Tensor, t: torch.Tensor | None = None,
                    eps: torch.Tensor | None = None):
        """Standardized action a [B,action_dim] -> (x_t, v_star, t).

        v_star = a - eps, fully detached. No learnable op touches it.
        """
        a = action.detach()
        if eps is None:
            eps = torch.randn_like(a)
        eps = eps.detach()
        if t is None:
            t = torch.rand(a.shape[0], 1, device=a.device, dtype=a.dtype)
        t = t.detach()
        x_t = (1 - t) * eps + t * a
        v_star = (a - eps).detach()
        return x_t, v_star, t

    def loss(self, slot_h: torch.Tensor, v_star: torch.Tensor) -> torch.Tensor:
        return TF.mse_loss(self.velocity(slot_h), v_star.detach())
