"""Latent cache: pre-encoded frame latents on disk, mmap-friendly .npy shards.

Format (per episode): one .npz-free .npy file, float16 array [T, D],
plus a JSON index mapping episode_id -> {path, length, dim, source, domain}.
Training reads latents only; raw video is never decoded in the train loop
(T4 requirement). Encoder is an interface: PlaceholderEncoder for smoke
tests, real Qwen3.5-0.8B vision tower plugs in later with same signature.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Protocol

import numpy as np


class EncoderInterface(Protocol):
    dim: int
    def encode_frames(self, frames: np.ndarray) -> np.ndarray:
        """frames uint8 [T,H,W,3] -> float16 latents [T,dim]"""
        ...


class PlaceholderEncoder:
    """Deterministic stand-in: per-frame hashed projection. NOT a real encoder;
    exists so cache/split/mixer can be smoke-tested before the vision tower lands."""
    def __init__(self, dim=256):
        self.dim = dim

    def encode_frames(self, frames: np.ndarray) -> np.ndarray:
        t = frames.shape[0]
        flat = frames.reshape(t, -1).astype(np.float32) / 255.0
        rng = np.random.default_rng(0)
        proj = rng.standard_normal((flat.shape[1], self.dim), dtype=np.float32) \
            / np.sqrt(flat.shape[1])
        return (flat @ proj).astype(np.float16)


class LatentCache:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.index_path = os.path.join(root, "index.json")
        self.index = {}
        if os.path.exists(self.index_path):
            with open(self.index_path) as f:
                self.index = json.load(f)

    def _shard_name(self, episode_id: str) -> str:
        return hashlib.sha256(episode_id.encode()).hexdigest()[:16] + ".npy"

    def put(self, episode_id: str, latents: np.ndarray, source: str, domain: str):
        assert latents.ndim == 2 and latents.dtype == np.float16
        name = self._shard_name(episode_id)
        np.save(os.path.join(self.root, name), latents)
        self.index[episode_id] = {
            "path": name, "length": int(latents.shape[0]),
            "dim": int(latents.shape[1]), "source": source, "domain": domain,
        }
        with open(self.index_path, "w") as f:
            json.dump(self.index, f, indent=1, sort_keys=True)

    def get(self, episode_id: str, start: int = 0, length: int | None = None,
            mmap: bool = True) -> np.ndarray:
        meta = self.index[episode_id]
        arr = np.load(os.path.join(self.root, meta["path"]),
                      mmap_mode="r" if mmap else None)
        if length is None:
            return arr[start:]
        assert start + length <= meta["length"], "cache read escapes episode"
        return arr[start:start + length]

    def __contains__(self, episode_id):
        return episode_id in self.index

    def __len__(self):
        return len(self.index)
