"""Latent flow matching v2 — collapse-proof.

v1 hole: pred and target both passed through the same learnable readout,
so zeroing the readout zeroed the loss (last400 == 0.0000 in 59/60 cells).

v2 rules:
  * Action encode/decode use a FIXED random projection (buffer, no grad).
    z1 = W @ action, readout = W^T @ slot. Nothing learnable in the
    target path, nothing learnable between slot and loss.
  * Velocity is compared directly in latent space:
        loss = MSE(slot_out, z1 - z0)
    slot_out is the slot residual after the loop rounds.
  * t is injected into the slot input via sinusoidal embedding + MLP,
    so the loop knows where on the flow path it is.
  * Zero prediction gives loss = E||z1-z0||^2/dim > 0. No free lunch.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as TF


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t [B,1] in [0,1] -> [B,dim] sinusoidal embedding."""
    half = dim // 2
    freqs = torch.exp(torch.arange(half, device=t.device, dtype=t.dtype)
                      * (-math.log(10000.0) / max(half - 1, 1)))
    args = t * 1000.0 * freqs.unsqueeze(0)
    emb = torch.cat([args.sin(), args.cos()], dim=1)
    if emb.shape[1] < dim:
        emb = TF.pad(emb, (0, dim - emb.shape[1]))
    return emb


class LatentFlowV2(nn.Module):
    def __init__(self, dim: int, action_dim: int, seed: int = 7):
        super().__init__()
        self.dim, self.action_dim = dim, action_dim
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(dim, action_dim, generator=g)
        W = W / W.norm(dim=0, keepdim=True) * math.sqrt(dim / action_dim)
        self.register_buffer("W", W)  # fixed, no grad, ever
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(),
                                      nn.Linear(dim, dim))

    def encode_action(self, action: torch.Tensor) -> torch.Tensor:
        return action @ self.W.T          # [B,dim], fixed projection

    def readout(self, slot: torch.Tensor) -> torch.Tensor:
        return slot @ self.W / (self.dim / self.action_dim)  # fixed decode

    def slot_input(self, action: torch.Tensor,
                   t: torch.Tensor | None = None,
                   z0: torch.Tensor | None = None):
        """Returns (slot_in [B,dim], target_v [B,dim], t [B,1])."""
        z1 = self.encode_action(action)
        if z0 is None:
            z0 = torch.randn_like(z1)
        if t is None:
            t = torch.rand(z1.shape[0], 1, device=z1.device, dtype=z1.dtype)
        zt = (1 - t) * z0 + t * z1
        slot_in = zt + self.time_mlp(sinusoidal(t, self.dim))
        return slot_in, z1 - z0, t

    def loss(self, slot_out: torch.Tensor, target_v: torch.Tensor) -> torch.Tensor:
        """Direct latent-space velocity MSE. No learnable projection."""
        return TF.mse_loss(slot_out, target_v.detach())
