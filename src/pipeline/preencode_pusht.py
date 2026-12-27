"""Pre-encode PushT window-start frames with frozen Qwen vision tower.

Output: data/cache/pusht_qwen_latents_fp16.npy  [N,1024] fp16
        data/cache/pusht_qwen_latents_index.npy [N] frame indices
        data/cache/pusht_qwen_latents_meta.json
Only window-start frames (horizon=16, stride=4, all episodes) are
encoded: ~5.5k frames instead of 25,650. CPU ~5 frames/s locally;
on Kaggle GPU the same script encodes far faster (device auto).
Train script mmaps the .npy; no vision tower needed at train time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.pusht import ROOT as PUSHT_ROOT, load_table, episode_bounds, make_windows

HORIZON, STRIDE, SIZE = 16, 4, 96
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "data", "cache")


def needed_starts():
    table = load_table()
    bounds = episode_bounds(table["episode_index"])
    wins = make_windows(table, bounds, sorted(bounds), HORIZON, stride=STRIDE)
    starts = np.array(sorted({s for _, s in wins}), dtype=np.int64)
    return starts, len(wins)


def decode_all_to_raw(path: str) -> int:
    """Decode whole video once to raw rgb24 file; return frame count."""
    if not os.path.exists(path):
        cmd = ["ffmpeg", "-v", "error", "-i",
               os.path.join(PUSHT_ROOT,
                            "videos/observation.image/chunk-000/file-000.mp4"),
               "-vf", f"scale={SIZE}:{SIZE}", "-f", "rawvideo",
               "-pix_fmt", "rgb24", path]
        subprocess.run(cmd, check=True)
    return os.path.getsize(path) // (SIZE * SIZE * 3)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    starts, n_wins = needed_starts()
    print(f"windows {n_wins} unique starts {len(starts)}", flush=True)
    raw_path = os.path.join(OUT_DIR, "pusht_frames_96.raw")
    n_frames = decode_all_to_raw(raw_path)
    print(f"decoded frames {n_frames}", flush=True)
    assert starts.max() < n_frames
    frames = np.memmap(raw_path, dtype=np.uint8, mode="r",
                       shape=(n_frames, SIZE, SIZE, 3))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    from model.qwen_encoder import QwenVisionEncoder
    enc = QwenVisionEncoder(device=device, dtype=dtype)
    print(f"encoder device={device} tensors={enc.n_visual_tensors}", flush=True)
    lat = np.empty((len(starts), 1024), dtype=np.float16)
    bs = 64 if device == "cuda" else 16
    t0 = time.time()
    for i in range(0, len(starts), bs):
        idx = starts[i:i + bs]
        z = enc.encode_frames(np.asarray(frames[idx]))
        lat[i:i + len(idx)] = z.numpy().astype(np.float16)
        if (i // bs) % 20 == 0 or i + bs >= len(starts):
            dt = time.time() - t0
            print(f"encode {min(i+bs,len(starts))}/{len(starts)} "
                  f"{(i+bs)/max(dt,1e-9):.1f} frames/s elapsed {dt:.0f}s",
                  flush=True)
    np.save(os.path.join(OUT_DIR, "pusht_qwen_latents_fp16.npy"), lat)
    np.save(os.path.join(OUT_DIR, "pusht_qwen_latents_index.npy"), starts)
    meta = {"horizon": HORIZON, "stride": STRIDE, "image_size": SIZE,
            "n_starts": int(len(starts)), "dim": 1024, "dtype": "float16",
            "encoder": "Qwen3.5-0.8B visual tower frozen, mean-pool merged tokens",
            "device": device, "seconds": time.time() - t0,
            "latent_std": float(lat.astype(np.float32).std()),
            "latent_norm_mean": float(
                np.linalg.norm(lat.astype(np.float32), axis=1).mean())}
    with open(os.path.join(OUT_DIR, "pusht_qwen_latents_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
