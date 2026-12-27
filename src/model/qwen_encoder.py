"""Frozen Qwen3.5-0.8B vision tower encoder (Phase 0, dim 1024).

Loads ONLY the visual tower weights (153 tensors, ~85M params) from the
local safetensors via selective loading -- the full 0.87B model is never
instantiated (local VM RAM is tight; Kaggle does not need the tower at
all once PushT latents are pre-encoded to .npy).

Frame -> vision tower -> mean-pool merged patch tokens -> [B,1024].
Tower frozen, eval mode, no grad. PushT frames are 96x96; the stock
processor would upscale to >=256x256 (shortest_edge=65536), so size is
pinned to the native 96x96 (multiple of patch16*merge2=32). Grid at
96x96: 6x6 patches -> 3x3=9 merged tokens per frame.
"""
from __future__ import annotations

import os
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = os.path.join(ROOT, "weights", "Qwen3.5-0.8B")


class QwenVisionEncoder(nn.Module):
    out_dim = 1024

    def __init__(self, path: str | None = None, device: str = "cpu",
                 dtype: torch.dtype = torch.float32, image_size: int = 96):
        super().__init__()
        from transformers import AutoConfig, AutoProcessor
        src = path or LOCAL
        assert os.path.isdir(src), f"weights dir missing: {src}"
        self.processor = AutoProcessor.from_pretrained(src)
        self.image_size = image_size
        config = AutoConfig.from_pretrained(src)
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5VisionModel)
        self.visual = Qwen3_5VisionModel(config.vision_config)
        self._load_visual_weights(src)
        for p in self.visual.parameters():
            p.requires_grad_(False)
        self.visual.eval().to(device=device, dtype=dtype)
        self.device, self.dtype = device, dtype

    def _load_visual_weights(self, src: str) -> None:
        from safetensors import safe_open
        import glob
        files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
        assert files, f"no safetensors in {src}"
        state = {}
        for fp in files:
            with safe_open(fp, framework="pt") as f:
                for k in f.keys():
                    if k.startswith("model.visual."):
                        state[k[len("model.visual."):]] = f.get_tensor(k)
        missing, unexpected = self.visual.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected visual keys: {unexpected[:5]}"
        real_missing = [m for m in missing if "rotary" not in m]
        assert not real_missing, f"missing visual keys: {real_missing[:5]}"
        self.n_visual_tensors = len(state)

    @torch.no_grad()
    def encode_frames(self, frames_uint8) -> torch.Tensor:
        """frames: np uint8 [N,H,W,3] -> float32 [N,1024] mean-pooled."""
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames_uint8]
        inputs = self.processor(
            images=imgs, return_tensors="pt",
            size={"shortest_edge": self.image_size ** 2,
                  "longest_edge": self.image_size ** 2})
        pixel = inputs["pixel_values"].to(self.device, self.dtype)
        grid = inputs["image_grid_thw"].to(self.device)
        out = self.visual(pixel, grid_thw=grid)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        counts = (grid[:, 0] * grid[:, 1] * grid[:, 2] // 4).tolist()
        assert sum(counts) == feats.shape[0], (
            f"token count mismatch: grid counts {counts} vs feats "
            f"{feats.shape[0]}")
        pooled, i = [], 0
        for c in counts:
            pooled.append(feats[i:i + c].float().mean(0))
            i += c
        return torch.stack(pooled).cpu()
