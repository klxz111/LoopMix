"""Frozen Qwen3.5-0.8B text-tower language encoder (Phase 2).

Selective load of model.language_model.* only (embed 254M + layers
498M + norm; vision/MTP never instantiated). Instruction -> last
hidden states mean-pooled over tokens -> [1024], same hidden size as
vision latents, pre-encoded once per episode (8192 texts = trivial).

Alternatives considered (PHASE2.md): provided 512-d language_embedding
(zero cost, foreign space, kept in cache as fallback/ablation);
embed_tokens-only mean pool (weak semantics); learned token embedding
(rejected: 248k vocab, no pretraining signal at our scale).
Memory: fp16 on T4 ~1.5GB; load AFTER vision encoding finishes and
free vision tower first -- never hold both towers + training at once.
Local CPU: bf16, a few texts only for validation.
"""
from __future__ import annotations

import glob
import os
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = os.path.join(ROOT, "weights", "Qwen3.5-0.8B")


class QwenTextEncoder(nn.Module):
    out_dim = 1024

    def __init__(self, path: str | None = None, device: str = "cpu",
                 dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        from transformers import AutoConfig, AutoTokenizer
        src = path or LOCAL
        assert os.path.isdir(src), f"weights dir missing: {src}"
        self.tokenizer = AutoTokenizer.from_pretrained(src)
        config = AutoConfig.from_pretrained(src)
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5TextModel)
        self.text = Qwen3_5TextModel(config.text_config)
        self._load_text_weights(src)
        for p in self.text.parameters():
            p.requires_grad_(False)
        self.text.eval().to(device=device, dtype=dtype)
        self.device, self.dtype = device, dtype

    def _load_text_weights(self, src: str) -> None:
        from safetensors import safe_open
        state = {}
        for fp in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
            with safe_open(fp, framework="pt") as f:
                for k in f.keys():
                    if k.startswith("model.language_model."):
                        state[k[len("model.language_model."):]] = f.get_tensor(k)
        missing, unexpected = self.text.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected text keys: {unexpected[:5]}"
        real_missing = [m for m in missing if "rotary" not in m]
        assert not real_missing, f"missing text keys: {real_missing[:5]}"
        self.n_text_tensors = len(state)

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """texts -> float32 [N,1024] mean-pooled last hidden."""
        enc = self.tokenizer(texts, return_tensors="pt", padding=True,
                             truncation=True, max_length=64)
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        out = self.text(input_ids=ids, attention_mask=mask)
        h = out.last_hidden_state.float()          # [B,T,1024]
        m = mask.unsqueeze(-1).float()
        return ((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu()
