"""PushT real-data loader (lerobot/pusht, MIT).

Parquet gives state/action/episode per frame; video mp4 (AV1, 96x96, 10fps)
is decoded with ffmpeg to raw frames on demand for a frame subset.
Windows never cross episodes (asserted).
"""
from __future__ import annotations
import os, subprocess
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "pusht")

def load_table(root=ROOT):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(root, "data/chunk-000/file-000.parquet"))
    d = {c: np.array(t.column(c).to_pylist()) for c in
         ["observation.state", "action", "episode_index", "frame_index",
          "next.reward"]}
    return d

def episode_bounds(ep):
    bounds, start = {}, 0
    for i in range(1, len(ep) + 1):
        if i == len(ep) or ep[i] != ep[start]:
            bounds[int(ep[start])] = (start, i); start = i
    return bounds

def decode_frames(indices, root=ROOT, size=32):
    """Decode frames -> uint8 [N,size,size,3]. Decodes whole video scaled
    (PushT: 25650 frames * 32*32*3 = 79MB) then picks indices; select-filter
    expressions overflow ffmpeg for thousands of indices."""
    cmd = ["ffmpeg", "-v", "error", "-i",
           os.path.join(root, "videos/observation.image/chunk-000/file-000.mp4"),
           "-vf", f"scale={size}:{size}", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(out, np.uint8)
    n = frames.size // (size * size * 3)
    frames = frames[:n * size * size * 3].reshape(n, size, size, 3)
    return frames[np.asarray(indices)]

def make_windows(table, bounds, episodes, horizon=8, stride=16):
    """(episode, start) windows fully inside one episode."""
    wins = []
    for e in episodes:
        s, en = bounds[e]
        for st in range(s, en - horizon, stride):
            assert table["episode_index"][st] == table["episode_index"][st + horizon - 1] == e
            wins.append((e, st))
    return wins
