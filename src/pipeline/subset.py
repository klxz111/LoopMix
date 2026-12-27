"""Subset extraction skeleton for Bridge/DROID/human data (NOT run this step).

Strategy (storage is the constraint): stream subset -> encode latent cache
(float16 [T,D] .npy) -> drop raw video. Never land full raw datasets.

Storage budget (latent cache, D=1024 fp16 = 2KB/frame; D=256 = 512B/frame):
  robot 80k traj x ~50 frames  = 4.0M frames -> 8.0GB @D1024 / 2.0GB @D256
  human 300k clips x ~30 frames = 9.0M frames -> 18GB @D1024 / 4.5GB @D256
  total latent cache           = 26GB @D1024 / 6.5GB @D256
  Kaggle: working 20GB (D256 fits; D1024 needs private dataset 200GB, fits)
  VM disk 149GB free (2026-12-26 measured): cache fits, raw does not.

Sources (verified 2026-12-26, see ../README.md table):
  BridgeData V2  CC BY 4.0   raw 441GB -> OXE RLDS stream, take 60k traj
  DROID          CC BY 4.0   RLDS 1.7TB -> droid_100 (~2GB) first, then 20k
  Ego4D          license-gated, evan must sign; DO NOT download unsigned
  SSv2           research-only, no redistribution
  EPIC-KITCHENS  CC BY-NC 4.0, subset by participant/modality

Each extractor must: yield Episode manifests, assert episode-level split,
encode via EncoderInterface, write LatentCache shards, log frames/bytes.
"""
from __future__ import annotations

BUDGET = {  # frames, latent GB at D=256 / D=1024
    "bridge": {"traj": 60_000, "frames_per": 50},
    "droid": {"traj": 20_000, "frames_per": 50},
    "human_ssv2_epic_ego4d": {"traj": 300_000, "frames_per": 30},
}

def budget_table():
    rows = []
    for k, v in BUDGET.items():
        frames = v["traj"] * v["frames_per"]
        rows.append((k, frames, frames * 512 / 1e9, frames * 2048 / 1e9))
    return rows

def extract_bridge(*a, **k): raise NotImplementedError("skeleton: OXE RLDS stream")
def extract_droid(*a, **k): raise NotImplementedError("skeleton: droid_100 first")
def extract_human(*a, **k): raise NotImplementedError("skeleton: Ego4D needs signed license")

if __name__ == "__main__":
    for name, frames, gb256, gb1024 in budget_table():
        print(f"{name}: {frames/1e6:.1f}M frames latent {gb256:.1f}GB@D256 {gb1024:.1f}GB@D1024")
