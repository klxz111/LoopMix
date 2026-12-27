"""Role-gated loop: unified g vs split g_think/g_action (Phase 3 prep).

Update (both arms, euler step):  h <- h + (g_role / R) * F(h)
  unified: one learnable scalar g for every token (Phase 2 winner form).
  split:   g_think for non-action tokens (vis/lang/thinking slots),
           g_action for the action slot. Two learnable scalars.
The ONLY difference between arms is gate parameterization. F, tokens,
init (gate logit 0 -> g=0.5), lr, data, loss are identical.

F contract: F(h) returns a DELTA (residual increment), same shape as h.
  - ToyF: pre-norm attn+MLP (local validation, Phase1/2 LoopBlock-like).
  - QwenLayerGroupF: selected Qwen3.5-0.8B text decoder layers.
    A decoder layer already adds its residual internally, so
    F(h) = LayerGroup(h) - h.  Without the subtraction the loop update
    would silently become h*(1+g/R) + ... (mix-like), not gated-add.
    Layers are frozen; LoRA adapters (manual, no peft dependency) on
    projection linears are the only trainable weights inside F.
    Causal masking is inherited from the decoder layers: token order
    [vis, lang, think..., action] puts action last so thinking tokens
    cannot see the noisy action slot (no x_t leakage into think role).
    This differs from Phase1/2 bidirectional LoopBlock; both arms share
    it, so the gate comparison is unaffected. Recorded in PREP.md.
"""
from __future__ import annotations

import glob
import math
import os

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_WEIGHTS = os.path.join(ROOT, "weights", "Qwen3.5-0.8B")
GATE_MODES = ("unified", "split")


class LoRALinear(nn.Module):
    """Frozen base Linear + trainable low-rank delta. y = Wx + (alpha/r) B A x."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        assert r > 0
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scaling = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scaling * (x @ self.lora_A.T @ self.lora_B.T)


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "out_proj")


def apply_lora(module: nn.Module, r: int = 8, alpha: float = 16.0,
               targets=LORA_TARGETS) -> list[str]:
    """Replace target nn.Linear in-place with LoRALinear. Returns names."""
    replaced = []
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
            replaced.append(name)
        else:
            replaced += [f"{name}.{n}" for n in
                         apply_lora(child, r, alpha, targets)]
    return replaced


class ToyF(nn.Module):
    """Pre-norm attn+MLP delta block (CPU validation / ablation floor)."""

    def __init__(self, dim: int = 1024, n_heads: int = 8, mlp_ratio: int = 2):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))

    def forward(self, h):
        x = self.ln(h)
        a, _ = self.attn(x, x, x, need_weights=False)
        return a + self.mlp(x)


class QwenLayerGroupF(nn.Module):
    """Selected frozen Qwen3.5 text decoder layers as loop delta F.

    Selective safetensors load: only model.language_model.layers.{i}.*
    for i in layer_ids (+ rotary embedding buffers, no weights).
    Embed tokens / vision / MTP are never instantiated.
    """

    def __init__(self, layer_ids=(20, 21, 22, 23), path: str | None = None,
                 lora_r: int = 8, lora_alpha: float = 16.0,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        from transformers import AutoConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding)
        src = path or LOCAL_WEIGHTS
        assert os.path.isdir(src), f"weights dir missing: {src}"
        config = AutoConfig.from_pretrained(src).text_config
        self.layer_ids = tuple(layer_ids)
        self.dim = config.hidden_size
        self.rotary = Qwen3_5TextRotaryEmbedding(config)
        self.layers = nn.ModuleList(
            Qwen3_5DecoderLayer(config, layer_idx=i) for i in self.layer_ids)
        self._load(src)
        for p in self.parameters():
            p.requires_grad_(False)
        self.lora_names = []
        if lora_r > 0:
            for li, layer in enumerate(self.layers):
                self.lora_names += [f"layers.{self.layer_ids[li]}.{n}"
                                    for n in apply_lora(layer, lora_r,
                                                        lora_alpha)]
        self.to(dtype=dtype)

    def _load(self, src: str) -> None:
        from safetensors import safe_open
        want = {f"model.language_model.layers.{i}." for i in self.layer_ids}
        state = {}
        for fp in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
            with safe_open(fp, framework="pt") as f:
                for k in f.keys():
                    for pre in want:
                        if k.startswith(pre):
                            li = self.layer_ids.index(
                                int(pre.split(".")[-2]))
                            state[f"layers.{li}." + k[len(pre):]] = \
                                f.get_tensor(k)
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
        real = [m for m in missing if "rotary" not in m]
        assert not real, f"missing keys: {real[:5]}"
        self.n_tensors_loaded = len(state)

    def forward(self, h):
        # h [B,T,1024]; causal decoder layers, no cache (full recompute
        # each loop round; seq is ~7 tokens so cache is pointless).
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        pos_emb = self.rotary(h, pos)
        out = h
        for layer in self.layers:
            out = layer(out, position_embeddings=pos_emb,
                        position_ids=pos, cache=None)
        return out - h  # delta: strip the layers' internal residual


class RoleGatedLoop(nn.Module):
    """h <- h + (g_role / R) * F(h), R rounds, F weight-shared.

    action_mask bool [B,T] marks action-slot tokens; every other token
    is think role. unified: g_think is g_action (same parameter object
    value via one logit). split: independent logits, same init 0.
    """

    def __init__(self, F: nn.Module, gate_mode: str = "unified"):
        super().__init__()
        assert gate_mode in GATE_MODES
        self.F, self.gate_mode = F, gate_mode
        self.gate_logit = nn.Parameter(torch.zeros(1))        # unified / think
        self.gate_logit_action = nn.Parameter(torch.zeros(1))  # split only

    def gates(self) -> dict:
        g_think = torch.sigmoid(self.gate_logit)
        g_action = (g_think if self.gate_mode == "unified"
                    else torch.sigmoid(self.gate_logit_action))
        return {"g_think": g_think, "g_action": g_action}

    def forward(self, h, rounds: int, action_mask: torch.Tensor,
                return_trace: bool = False):
        assert rounds >= 1
        g = self.gates()
        g_tok = torch.where(action_mask.unsqueeze(-1),
                            g["g_action"], g["g_think"]).to(h.dtype)
        trace = [h]
        for _ in range(rounds):
            h = h + (g_tok / rounds) * self.F(h)
            trace.append(h)
        return (h, trace) if return_trace else h

    def gate_report(self, rounds: int) -> dict:
        with torch.no_grad():
            g = self.gates()
            gt, ga = float(g["g_think"]), float(g["g_action"])
        return {"gate_mode": self.gate_mode, "g_think": gt, "g_action": ga,
                "g_unified": gt if self.gate_mode == "unified" else None,
                "effective_step_think": gt / rounds,
                "effective_step_action": ga / rounds,
                "gate_curve_think": [gt] * rounds,
                "gate_curve_action": [ga] * rounds}
