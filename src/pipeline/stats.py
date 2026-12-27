"""Normalization stats that travel with the checkpoint.

Rule: stats are computed on train split only, serialized into checkpoint
meta JSON, and loaded from there at eval time. Never recompute at eval,
never compute on val/test (train/eval statistic mismatch was a past bug).
"""
from __future__ import annotations

import json
import os

import numpy as np


class NormStats:
    def __init__(self, mean, std, count, computed_on="train"):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.count = int(count)
        self.computed_on = computed_on

    @classmethod
    def from_arrays(cls, arrays, computed_on="train"):
        assert computed_on == "train", "stats must be computed on train split only"
        x = np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1, np.asarray(a).shape[-1])
                            for a in arrays], axis=0)
        std = x.std(axis=0)
        std[std == 0] = 1.0
        return cls(x.mean(axis=0), std, x.shape[0], computed_on)

    def normalize(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std

    def denormalize(self, x):
        return np.asarray(x, dtype=np.float64) * self.std + self.mean

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(),
                "count": self.count, "computed_on": self.computed_on}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mean"], d["std"], d["count"], d["computed_on"])


def save_checkpoint_meta(path: str, stats: dict[str, NormStats], extra: dict | None = None):
    meta = {"norm_stats": {k: v.to_dict() for k, v in stats.items()},
            "extra": extra or {}}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=1)


def load_checkpoint_meta(path: str):
    with open(path) as f:
        meta = json.load(f)
    stats = {k: NormStats.from_dict(v) for k, v in meta["norm_stats"].items()}
    return stats, meta.get("extra", {})
