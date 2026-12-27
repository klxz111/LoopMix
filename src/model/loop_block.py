"""Loop block: weight-shared iteration over a residual stream.

Experimental variables (plan 2026-12-26):
  update in {add, replace, gated, mix}
    add:     h <- h + F(h)
    replace: h <- F(h)
    gated:   h <- h + g * F(h), g = sigmoid(learned scalar per round-slot)
    mix:     h <- alpha*h + (1-alpha)*F(h), alpha learnable in (0,1);
             optional position split: thinking positions use `add`,
             action-slot positions use `replace` (mix_mode='position').
  norm in {pre, post, reset}
    pre:   F sees LN(h); stream itself unnormalized (norm can grow)
    post:  h <- LN(update(h)) every round (stream norm pinned)
    reset: h <- LN(h) at round start, then update without extra norm
           (scale reset each round, direction carries information)

Action enters latent: action-slot positions hold a noisy latent that is
transported by flow matching; loop rounds are flow steps. No action head:
readout is a linear projection of the slot residual (a measurement, not
a separate network with its own dynamics).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as TF

UPDATES = ("add", "replace", "gated", "mix")
NORMS = ("pre", "post", "reset")


class LoopBlock(nn.Module):
    def __init__(self, dim: int, update: str = "add", norm: str = "pre",
                 n_heads: int = 4, mlp_ratio: int = 2, mix_mode: str = "alpha"):
        super().__init__()
        assert update in UPDATES and norm in NORMS
        assert mix_mode in ("alpha", "position")
        self.dim, self.update, self.norm, self.mix_mode = dim, update, norm, mix_mode
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))
        self.ln = nn.LayerNorm(dim)
        # gated: one learnable gate logit; mix-alpha: one learnable logit.
        self.gate_logit = nn.Parameter(torch.zeros(1))
        self.alpha_logit = nn.Parameter(torch.zeros(1))

    def _F(self, h: torch.Tensor) -> torch.Tensor:
        x = self.ln(h) if self.norm == "pre" else h
        a, _ = self.attn(x, x, x, need_weights=False)
        return a + self.mlp(x)

    def step(self, h: torch.Tensor, action_mask: torch.Tensor | None = None,
             step_scale: float = 1.0) -> torch.Tensor:
        """One loop round. action_mask: bool [B,T] marking action slots.

        step_scale (Phase 2 step-size ablation, default 1.0 = original):
          add:   h <- h + step_scale * F(h)
          gated: h <- h + g * step_scale * F(h)   (gate and step multiply)
        Euler arm passes step_scale = 1/rounds. replace/mix have no
        step-size semantics here; step_scale != 1 raises for them so the
        ablation variable can never silently change their meaning.
        """
        if self.norm == "reset":
            h = self.ln(h)
        f = self._F(h)
        if self.update == "add":
            out = h + step_scale * f
        elif self.update == "replace":
            assert step_scale == 1.0, "step_scale undefined for replace"
            out = f
        elif self.update == "gated":
            out = h + torch.sigmoid(self.gate_logit) * step_scale * f
        else:  # mix
            assert step_scale == 1.0, "step_scale undefined for mix"
            if self.mix_mode == "alpha":
                a = torch.sigmoid(self.alpha_logit)
                out = a * h + (1 - a) * f
            else:  # position: thinking=add, action slots=replace
                assert action_mask is not None, "position mix needs action_mask"
                m = action_mask.unsqueeze(-1).to(h.dtype)
                out = (1 - m) * (h + f) + m * f
        if self.norm == "post":
            out = self.ln(out)
        return out

    def forward(self, h: torch.Tensor, rounds: int,
                action_mask: torch.Tensor | None = None,
                return_trace: bool = False, step_scale: float = 1.0):
        trace = [h]
        for _ in range(rounds):
            h = self.step(h, action_mask, step_scale=step_scale)
            trace.append(h)
        return (h, trace) if return_trace else h


class LatentFlowAction(nn.Module):
    """Flow matching inside latent action slots. No action head.

    Slot residual z_t should transport noise z_0 ~ N(0,I) to the target
    action latent z_1 (encoded real action) along z_t=(1-t)z_0 + t z_1.
    The loop block's rounds act as flow steps; velocity is read from the
    slot residual by a single linear projection.
    """
    def __init__(self, dim: int, action_dim: int):
        super().__init__()
        self.readout = nn.Linear(dim, action_dim)   # measurement, not a head
        self.action_proj = nn.Linear(action_dim, dim)  # encode target into latent

    def loss(self, slot_h: torch.Tensor, action: torch.Tensor,
             t: torch.Tensor | None = None) -> torch.Tensor:
        """slot_h [B,dim] current slot residual; action [B,action_dim]."""
        z1 = self.action_proj(action)
        z0 = torch.randn_like(z1)
        if t is None:
            t = torch.rand(z1.shape[0], 1, device=z1.device, dtype=z1.dtype)
        zt = (1 - t) * z0 + t * z1
        target_v = z1 - z0
        pred_v = self.readout(slot_h + zt)  # slot carries flow state
        # velocity in latent space: project target through readout space
        return TF.mse_loss(pred_v, self.readout(target_v.detach()))

    @torch.no_grad()
    def sample(self, block: LoopBlock, h: torch.Tensor, rounds: int,
               action_mask: torch.Tensor) -> list[torch.Tensor]:
        """Anytime readout: action estimate after each round."""
        outs, cur = [], h
        for _ in range(rounds):
            cur = block.step(cur, action_mask)
            slots = cur[action_mask]           # [B,dim] if one slot per row
            outs.append(self.readout(slots))
        return outs
