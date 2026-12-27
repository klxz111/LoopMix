"""Smoke tests on synthetic data. Run: python3 tests/smoke_test.py"""
import os
import sys
import tempfile
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline import (Episode, split_episodes, make_windows,
                      assert_window_within_episode, CrossEpisodeWindowError,
                      RatioMixer, LatentCache, PlaceholderEncoder,
                      NormStats, save_checkpoint_meta, load_checkpoint_meta)

PASS = []
def check(name, cond):
    PASS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    assert cond, name

# --- synthetic episodes: 80 robot + 120 human ---
eps = [Episode(f"bridge-{i}", "bridge", "robot", length=40, has_action=True)
       for i in range(80)]
eps += [Episode(f"ssv2-{i}", "ssv2", "human", length=30, has_action=False)
        for i in range(120)]

train, val, test = split_episodes(eps, val_frac=0.05, test_frac=0.05, seed=42)
check(f"split sizes train={len(train)} val={len(val)} test={len(test)} sum=200",
      len(train) + len(val) + len(test) == 200)
check("split deterministic", split_episodes(eps, seed=42)[0][0] == train[0])

# --- window guard: legal windows emitted, cross-episode window intercepted ---
ep = Episode("bridge-0", "bridge", "robot", length=40, has_action=True)
wins = make_windows(ep, obs_len=4, act_len=8, stride=4)
check(f"legal windows count={len(wins)} (expect 8)", len(wins) == 8)
try:
    assert_window_within_episode(ep, start=35, horizon=12)  # 35+12=47 > 40
    check("cross-episode window intercepted", False)
except CrossEpisodeWindowError as e:
    check(f"cross-episode window intercepted: {e}", True)
try:
    assert_window_within_episode(ep, start=-1, horizon=4)
    check("negative-start window intercepted", False)
except CrossEpisodeWindowError:
    check("negative-start window intercepted", True)

# --- 4:6 mixer exact ratio ---
mixer = RatioMixer([f"r{i}" for i in range(80)],
                   [f"h{i}" for i in range(120)], seed=42)
counts = Counter(d for d, _ in mixer.stream(1000))
check(f"mixer 1000 samples robot={counts['robot']} human={counts['human']} (expect 400/600)",
      counts["robot"] == 400 and counts["human"] == 600)
for i, batch in enumerate(mixer.batches(batch_size=20, n_batches=5)):
    c = Counter(d for d, _ in batch)
    assert c["robot"] == 8 and c["human"] == 12, (i, c)
check("every batch of 20 is exactly 8 robot / 12 human", True)

# --- latent cache round-trip with placeholder encoder ---
with tempfile.TemporaryDirectory() as td:
    enc = PlaceholderEncoder(dim=256)
    frames = np.random.default_rng(1).integers(0, 256, (40, 96, 96, 3), dtype=np.uint8)
    lat = enc.encode_frames(frames)
    check(f"placeholder latents shape={lat.shape} dtype={lat.dtype}",
          lat.shape == (40, 256) and lat.dtype == np.float16)
    cache = LatentCache(td)
    cache.put("bridge-0", lat, source="bridge", domain="robot")
    back = np.asarray(cache.get("bridge-0", start=4, length=8))
    check("cache window round-trip exact", np.array_equal(back, lat[4:12]))
    try:
        cache.get("bridge-0", start=35, length=12)
        check("cache escape read intercepted", False)
    except AssertionError:
        check("cache escape read intercepted", True)

# --- norm stats travel with checkpoint ---
actions = [np.random.default_rng(2).normal(0, 1, (100, 7)),
           np.random.default_rng(3).normal(5, 2, (100, 7))]
stats = NormStats.from_arrays(actions)
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "ckpt_meta.json")
    save_checkpoint_meta(p, {"action": stats}, extra={"config": "accumulate+pre"})
    loaded, extra = load_checkpoint_meta(p)
    check("checkpoint meta round-trip (mean/std/count/extra)",
          np.allclose(loaded["action"].mean, stats.mean)
          and loaded["action"].count == 200
          and extra["config"] == "accumulate+pre")
    x = np.array([[1.0] * 7])
    check("normalize/denormalize inverse",
          np.allclose(loaded["action"].denormalize(loaded["action"].normalize(x)), x))
try:
    NormStats.from_arrays(actions, computed_on="val")
    check("stats on val split rejected", False)
except AssertionError:
    check("stats on val split rejected", True)

print(f"\nALL {len(PASS)} CHECKS PASSED")
