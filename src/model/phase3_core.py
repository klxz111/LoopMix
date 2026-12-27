"""Phase 3 (revised): prelude -> looped core -> coda, Qwen3.5-0.8B body.

Evan revision 2026-12-27, abolishes layers20-23 + LoRA r8 scheme:
  * Loop block = MIDDLE layers 12-15 (3x linear_attention + 1x
    full_attention, same block pattern as any aligned 4-layer group;
    10-13 would put full_attention second, 12-15 keeps it last).
    Prelude = layers 0-11, coda = layers 16-23. Raw features never
    jump into tail layers: every token traverses prelude first.
  * Looped core FULLY unfrozen (~83M full-parameter training, no LoRA).
    Prelude / coda / embed_tokens frozen (coda low-lr optional, default
    frozen). Vision tower frozen (cache latents, Phase 2).
  * Language = real token sequence (embed_tokens, frozen 254M), never
    mean-pooled to 1 token.
  * think slots renamed register x4 (no auxiliary supervision; calling
    them thinking would mislead conclusions). Small-scale init aligned
    to embedding scale + LayerNorm*scale in the trainer, never std=1.0
    (norm 32) naked into pretrained layers.
  * Update h += (g_role / R) * F(h), F(h) = Core(h) - h (delta form;
    decoder layers already add residual internally). Gates: unified
    single g vs split g_context (lang/vis/register) / g_action.
    Step-0 relative update ||(g/R)F(h)|| / ||h|| is measured and
    reported per round; target a few percent, not 0.44% identity-like.
"""
from __future__ import annotations

import functools
import glob
import inspect
import os

import torch
import torch.nn as nn
import torch.utils.checkpoint as _ckpt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_WEIGHTS = os.path.join(ROOT, "weights", "Qwen3.5-0.8B")
GATE_MODES = ("unified", "split")
CORE_LAYERS = (12, 13, 14, 15)

# --- OOM fix (2026-12-27 smoke: batch128 step0 CUDA OOM, 14.24/14.56GiB)
# Root cause: flash-linear-attention absent on Kaggle -> reference
# torch_chunk_gated_delta_rule, chunk_size=64 default pads T~15 to 64
# and computes/saves everything fp32. One q/k/v tensor at B128/H16:
# 67MB; ~10-15 such + pairwise 34MB tensors saved per linear layer for
# backward, x39 linear passes (prelude9 + core3x8 + coda6) = >10GB of
# saved activations. Static weights+grad+Adam is only ~2.7GB; no logits
# are ever computed (embed lookup only, no lm_head in this module).
# Fixes, semantics-preserving:
#  1. per-layer gradient checkpointing (prelude/core/coda): activations
#     recomputed in backward, only layer inputs saved.
#  2. linear chunk_size 64 -> 16: T~15 pads to 16 not 64 (4x smaller
#     qkv, 16x smaller pairwise). Math identical; verified locally
#     maxdiff=0.0 vs chunk64 on random qkv (fp32 reference impl).
_orig_chunk_rule = None


def set_linear_chunk(chunk: int) -> None:
    """Pin reference gated-delta-rule chunk_size (0 = leave default 64).
    Monkeypatches the transformers module global the GatedDeltaNet
    forward looks up at call time. Idempotent; asserts the installed
    transformers actually exposes chunk_size so a version drift fails
    loudly instead of silently keeping 64."""
    global _orig_chunk_rule
    if not chunk:
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as _m
    if _orig_chunk_rule is None:
        _orig_chunk_rule = _m.torch_chunk_gated_delta_rule
        params = inspect.signature(_orig_chunk_rule).parameters
        assert "chunk_size" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in params.values()), \
            "transformers chunk rule accepts no chunk_size"
    _m.torch_chunk_gated_delta_rule = functools.partial(
        _orig_chunk_rule, chunk_size=int(chunk))


class PreludeLoopCoda(nn.Module):
    """embed -> prelude(0-11, frozen) -> loop core(12-15, trainable,
    R rounds, gated delta) -> coda(16-23, frozen) -> final norm."""

    def __init__(self, path: str | None = None, core_layers=CORE_LAYERS,
                 gate_mode: str = "unified", gate_init_g: float = 0.5,
                 dtype_frozen: torch.dtype = torch.float16,
                 dtype_core: torch.dtype = torch.float32,
                 coda_trainable: bool = False,
                 grad_checkpoint=True,
                 linear_chunk: int = 16,
                 assume_no_padding: bool = False):
        # grad_checkpoint: True/"all" | False/"none" | "frozen"
        # (prelude+coda only, core free: saves recompute on 32/52
        # layer passes) | "core" (core only). Speed probe picks.
        super().__init__()
        from transformers import AutoConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding,
            Qwen3_5RMSNorm)
        assert gate_mode in GATE_MODES
        assert 0 < gate_init_g < 1
        _gc = {True: "all", False: "none"}.get(grad_checkpoint,
                                                grad_checkpoint)
        assert _gc in ("all", "none", "frozen", "core"), _gc
        self.grad_checkpoint = _gc
        self.assume_no_padding = bool(assume_no_padding)
        self._mask_cache = {}
        self.return_info = True  # always (out, info); DDP wrapper
        # discards info on training path
        self.linear_chunk = int(linear_chunk)
        set_linear_chunk(self.linear_chunk)
        src = path or LOCAL_WEIGHTS
        assert os.path.isdir(src), f"weights dir missing: {src}"
        config = AutoConfig.from_pretrained(src).text_config
        config._attn_implementation = "sdpa"  # eager path dtype-breaks
        # with mixed fp16/fp32 stages; sdpa handles additive mask
        self.config = config
        self.dim = config.hidden_size
        self.core_layers = tuple(core_layers)
        lo, hi = min(self.core_layers), max(self.core_layers)
        assert list(self.core_layers) == list(range(lo, hi + 1)), \
            "core must be contiguous"
        self.prelude_ids = tuple(range(0, lo))
        self.coda_ids = tuple(range(hi + 1, config.num_hidden_layers))
        self.gate_mode = gate_mode
        self.rotary = Qwen3_5TextRotaryEmbedding(config)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.prelude = nn.ModuleList(
            Qwen3_5DecoderLayer(config, layer_idx=i)
            for i in self.prelude_ids)
        self.core = nn.ModuleList(
            Qwen3_5DecoderLayer(config, layer_idx=i)
            for i in self.core_layers)
        self.coda = nn.ModuleList(
            Qwen3_5DecoderLayer(config, layer_idx=i)
            for i in self.coda_ids)
        self.final_norm = Qwen3_5RMSNorm(config.hidden_size,
                                         eps=config.rms_norm_eps)
        self._load(src)
        # freeze everything except core (+ optionally coda)
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.core.parameters():
            p.requires_grad_(True)
        if coda_trainable:
            for p in self.coda.parameters():
                p.requires_grad_(True)
        # dtypes: frozen fp16 (T4) / bf16 (CPU probe), core fp32 master
        self.embed.to(dtype_frozen)
        self.prelude.to(dtype_frozen)
        self.coda.to(dtype_frozen if not coda_trainable else dtype_core)
        self.final_norm.to(dtype_frozen if not coda_trainable else dtype_core)
        self.core.to(dtype_core)
        self.dtype_frozen, self.dtype_core = dtype_frozen, dtype_core
        logit = torch.log(torch.tensor(gate_init_g / (1 - gate_init_g)))
        self.gate_logit = nn.Parameter(logit.clone().reshape(1))
        self.gate_logit_action = nn.Parameter(logit.clone().reshape(1))
        self.gate_init_g = gate_init_g

    def _load(self, src: str) -> None:
        from safetensors import safe_open
        groups = [("prelude", self.prelude_ids), ("core", self.core_layers),
                  ("coda", self.coda_ids)]
        state = {}
        for fp in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
            with safe_open(fp, framework="pt") as f:
                for k in f.keys():
                    if k == "model.language_model.embed_tokens.weight":
                        state["embed.weight"] = f.get_tensor(k)
                    elif k == "model.language_model.norm.weight":
                        state["final_norm.weight"] = f.get_tensor(k)
                    else:
                        for name, ids in groups:
                            for li, i in enumerate(ids):
                                pre = f"model.language_model.layers.{i}."
                                if k.startswith(pre):
                                    state[f"{name}.{li}." + k[len(pre):]] = \
                                        f.get_tensor(k)
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
        real = [m for m in missing if "rotary" not in m]
        assert not real, f"missing keys: {real[:5]}"
        self.n_tensors_loaded = len(state)

    def gates(self) -> dict:
        g_ctx = torch.sigmoid(self.gate_logit)
        if self.gate_mode == "unified":
            # 0-coefficient use of gate_logit_action: value and
            # gate_logit gradient identical to plain g_ctx, action
            # grad exactly 0 (AdamW wd=0 -> stays at init). This
            # keeps every trainable param in the graph so DDP can run
            # find_unused_parameters=False in BOTH arms. The old
            # unified-only find_unused=True crashed on Kaggle DDP
            # ("Expected to mark a variable ready only once"):
            # special.velocity/readout params are used OUTSIDE the
            # DDP wrapper forward (loss computed in trainer), and
            # find_unused graph traversal + autograd hooks mark them
            # ready twice. Split (find_unused=False) was unaffected.
            # Reproduced locally gloo toy: unified+find_unused crash,
            # split+find_unused crash, no-checkpoint same crash,
            # readout-inside-forward OK, dummy-zero+False OK.
            g_act = g_ctx + 0.0 * torch.sigmoid(self.gate_logit_action)
        else:
            g_act = torch.sigmoid(self.gate_logit_action)
        return {"g_context": g_ctx, "g_action": g_act}

    def _run_layers(self, layers, h, pos_emb, pos_ids, attn_mask,
                    stage="core"):
        # full_attention layers need 4D additive causal+padding mask;
        # linear_attention takes the 2D padding mask (verified against
        # transformers 5.27.1 Qwen3_5DecoderLayer: eager attn adds mask
        # to [B,H,T,T] weights, linear_attn consumes [B,T]).
        B, T = attn_mask.shape
        if self.assume_no_padding:
            # trainer length-groups batches: mask is all-ones by
            # construction, so 4D mask is pure causal, broadcastable
            # [1,1,T,T], cached per (T,dtype,device). No per-step
            # B*T*T masked_fill, no .all() sync to verify.
            key = (T, h.dtype, h.device)
            mask4d = self._mask_cache.get(key)
            if mask4d is None:
                causal = torch.ones(T, T, dtype=torch.bool,
                                    device=h.device).tril()
                mask4d = torch.zeros(1, 1, T, T, dtype=h.dtype,
                                     device=h.device)
                mask4d = mask4d.masked_fill(~causal, -1e4)
                self._mask_cache[key] = mask4d
        else:
            causal = torch.ones(T, T, dtype=torch.bool,
                                device=h.device).tril()
            allowed = causal.unsqueeze(0) & attn_mask.bool().unsqueeze(1)
            mask4d = torch.zeros(B, 1, T, T, dtype=torch.float32,
                                 device=h.device)
            mask4d = mask4d.masked_fill(~allowed.unsqueeze(1), -1e4)
        pos_emb = tuple(p.to(h.dtype) for p in pos_emb)  # rotary fp32
        # would upcast q/k and dtype-break attention vs bf16/fp16 v
        for layer in layers:
            m = (mask4d if mask4d.dtype == h.dtype
                 else mask4d.to(h.dtype)) if layer.block_type == \
                "full_attention" else attn_mask

            def _call(x, _layer=layer, _m=m):
                return _layer(x, position_embeddings=pos_emb,
                              attention_mask=_m, position_ids=pos_ids,
                              cache=None)

            # Per-layer checkpointing incl. FROZEN prelude/coda: their
            # params need no grad, but autograd still saves every
            # activation to reach core/special params -- that saved
            # set is the OOM. Recompute in backward instead. No
            # dropout anywhere, so recompute is exact. Skip under
            # no_grad (eval) and when input carries no grad.
            _ckpt_on = self.grad_checkpoint == "all" or \
                self.grad_checkpoint == stage or \
                (self.grad_checkpoint == "frozen" and stage != "core")
            if (_ckpt_on and torch.is_grad_enabled()
                    and h.requires_grad):
                h = _ckpt.checkpoint(_call, h, use_reentrant=False)
            else:
                h = _call(h)
        return h

    def forward(self, h, attn_mask, action_mask, rounds: int = 8,
                return_trace: bool = False, collect_stats: bool = True):
        """h [B,T,dim] input embeddings (lang/vis/register/action already
        assembled by trainer), attn_mask [B,T] 1=valid (left-padded lang),
        action_mask [B,T] bool. Returns (out_normed, info dict)."""
        assert rounds >= 1
        if self.assume_no_padding:
            pos_ids = torch.arange(attn_mask.shape[1],
                                   device=h.device).unsqueeze(0) \
                .expand_as(attn_mask)
        else:
            pos_ids = (attn_mask.cumsum(1) - 1).clamp(min=0)
        pos_emb = self.rotary(h.float(), pos_ids)
        # prelude (frozen dtype)
        x = self._run_layers(self.prelude, h.to(self.dtype_frozen),
                             pos_emb, pos_ids, attn_mask,
                             stage="prelude").float()
        # looped core (fp32 master)
        g = self.gates()
        g_tok = torch.where(action_mask.unsqueeze(-1),
                            g["g_action"], g["g_context"]).float()
        trace = [x] if return_trace else []
        rel_updates, delta_norms, h_norms = [], [], []
        for _ in range(rounds):
            core_out = self._run_layers(self.core, x, pos_emb, pos_ids,
                                        attn_mask, stage="core")
            delta = core_out - x
            step = (g_tok / rounds) * delta
            if collect_stats:
                # 3 float() GPU syncs per round: ONLY step0/eval.
                # Training steps skip (was 24 syncs/step stalling
                # the launch queue -- pure util loss, no science).
                with torch.no_grad():
                    valid = attn_mask.bool().unsqueeze(-1)
                    rel = (step.norm(dim=-1)
                           / x.norm(dim=-1).clamp(min=1e-6))
                    rel_updates.append(float(rel[attn_mask.bool()].mean()))
                    delta_norms.append(float(
                        delta[valid.expand_as(delta)].reshape(-1, self.dim)
                        .norm(dim=-1).mean()))
                    h_norms.append(float(
                        x[valid.expand_as(x)].reshape(-1, self.dim)
                        .norm(dim=-1).mean()))
            x = x + step
            if return_trace:
                trace.append(x)
        # coda + final norm
        y = self._run_layers(self.coda, x.to(self.coda[0].input_layernorm
                                             .weight.dtype),
                             pos_emb, pos_ids, attn_mask, stage="coda")
        y = self.final_norm(y).float()
        info = {"rel_updates": rel_updates, "delta_norms": delta_norms,
                "core_h_norms": h_norms, "trace": trace if return_trace
                else None,
                **(self.gate_report(rounds) if collect_stats else {})}
        return (y, info) if self.return_info else y

    def gate_report(self, rounds: int) -> dict:
        with torch.no_grad():
            g = self.gates()
            gc, ga = float(g["g_context"]), float(g["g_action"])
        return {"gate_mode": self.gate_mode, "g_context": gc,
                "g_action": ga, "g_think": gc,  # alias: pre-rename name
                "g_unified": gc if self.gate_mode == "unified" else None,
                "effective_step_context": gc / rounds,
                "effective_step_action": ga / rounds,
                "gate_curve_context": [gc] * rounds,
                "gate_curve_action": [ga] * rounds,
                "gate_curve_think": [gc] * rounds}

    def param_counts(self) -> dict:
        def n(mod):
            return sum(p.numel() for p in mod.parameters())
        return {"embed": n(self.embed), "prelude": n(self.prelude),
                "core": n(self.core), "coda": n(self.coda),
                "trainable": sum(p.numel() for p in self.parameters()
                                 if p.requires_grad)}
