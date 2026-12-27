"""BridgeData V2 OXE RLDS streaming subset (Phase 2).

Source (verified 2026-12-26 by GCS JSON API + 1-shard parse):
  gs://gresearch/robotics/bridge_data_v2/0.0.1/
  train 53,191 episodes / 1024 shards / 117.1 GB
  val    6,872 episodes /  128 shards /  15.4 GB
  shard ~52 episodes, ~114 MB. Public HTTPS, no auth:
  https://storage.googleapis.com/gresearch/robotics/bridge_data_v2/0.0.1/
      bridge_data_v2-train.tfrecord-00000-of-01024

Pure-python TFRecord + tf.train.Example protobuf parser: NO tensorflow
dependency (Kaggle TF version drift cannot break this). Fields per
episode (flattened steps):
  steps/observation/image_0  JPEG bytes 256x256 (image_1..3 mostly
                             ~1KB dummy frames in shard0; use image_0)
  steps/observation/state    float [T*7]
  steps/action               float [T*7] delta EE xyz+rpy+gripper
  steps/language_instruction bytes [T] (same string repeated)
  steps/language_embedding   float [T*512] unit-norm, zero if no lang
  episode_metadata/has_language int; shard0: 35/50 labeled (70%)

Subset strategy: STRIDED shard selection across all 1024 train shards
(shard order may cluster by scene/task; striding buys diversity),
download one shard -> parse -> keep has_language episodes -> encode ->
DELETE shard. Peak disk = 1 shard + cache. Never land the full set.
License: BridgeData V2 data CC BY 4.0 (recorded 2026-12-26; attribute
Walke et al. 2023 in any external writeup).
"""
from __future__ import annotations

import hashlib
import os
import struct
import time
import urllib.request

BASE = ("https://storage.googleapis.com/gresearch/robotics/"
        "bridge_data_v2/0.0.1")
N_TRAIN_SHARDS = 1024
EP_PER_SHARD = 53191 / 1024          # 51.9 measured from dataset_info
LABELED_FRAC = 0.70                  # shard0 measured 35/50; re-measure live
SHARD_MB = 117.1e3 / 1024            # ~114 MB


def shard_url(idx: int, split: str = "train") -> str:
    total = 1024 if split == "train" else 128
    return f"{BASE}/bridge_data_v2-{split}.tfrecord-{idx:05d}-of-{total:05d}"


def strided_shards(n_shards: int, total: int = N_TRAIN_SHARDS,
                   offset: int = 0) -> list[int]:
    """Evenly spaced shard indices across the whole split."""
    assert 0 < n_shards <= total
    step = total / n_shards
    return sorted({(offset + int(i * step)) % total for i in range(n_shards)})


def shards_for_labeled(target_labeled: int) -> int:
    import math
    return math.ceil(target_labeled / (EP_PER_SHARD * LABELED_FRAC))


# ---- TFRecord / Example parsing (no tensorflow) ----

def iter_records(path: str):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            n = struct.unpack("<Q", head[:8])[0]
            data = f.read(n)
            f.read(4)  # crc
            if len(data) < n:
                raise IOError(f"truncated tfrecord in {path}")
            yield data


def _varint(b: bytes, i: int):
    r = s = 0
    while True:
        x = b[i]; i += 1
        r |= (x & 0x7F) << s
        if not x & 0x80:
            return r, i
        s += 7


def _fields(b: bytes):
    i = 0
    while i < len(b):
        tag, i = _varint(b, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _varint(b, i); yield fn, v
        elif wt == 2:
            n, i = _varint(b, i); yield fn, b[i:i + n]; i += n
        elif wt == 5:
            yield fn, b[i:i + 4]; i += 4
        elif wt == 1:
            yield fn, b[i:i + 8]; i += 8
        else:
            raise ValueError(f"bad wire type {wt}")


def parse_example(data: bytes) -> dict:
    """tf.train.Example -> {key: (kind, list)} kind in bytes/float/int."""
    out = {}
    for fn, feat in _fields(data):
        if fn != 1:
            continue
        for _, entry in _fields(feat):
            key = val = None
            for fn3, v3 in _fields(entry):
                if fn3 == 1:
                    key = v3.decode()
                elif fn3 == 2:
                    for fn4, v4 in _fields(v3):
                        if fn4 == 1:
                            val = ("bytes", [x for _, x in _fields(v4)])
                        elif fn4 == 2:
                            raw = b"".join(x for _, x in _fields(v4))
                            val = ("float", list(struct.unpack(
                                "<%df" % (len(raw) // 4), raw)))
                        elif fn4 == 3:
                            ints = []
                            for _, x in _fields(v4):
                                i = 0
                                while i < len(x):
                                    z, i = _varint(x, i)
                                    ints.append(z - (1 << 64) if z >> 63 else z)
                            val = ("int", ints)
            if key is not None:
                out[key] = val
    return out


def episode_from_example(ex: dict) -> dict:
    """Flattened RLDS example -> episode dict (numpy arrays)."""
    import numpy as np
    act = np.asarray(ex["steps/action"][1], dtype=np.float32).reshape(-1, 7)
    T = len(act)
    state = np.asarray(ex["steps/observation/state"][1],
                       dtype=np.float32).reshape(T, 7)
    lang = ex["steps/language_instruction"][1][0].decode(errors="replace")
    emb = np.asarray(ex["steps/language_embedding"][1],
                     dtype=np.float32).reshape(T, 512)[0]
    return {
        "episode_id": int(ex["episode_metadata/episode_id"][1][0]),
        "has_language": bool(ex["episode_metadata/has_language"][1][0]),
        "language": lang,
        "language_embedding512": emb,
        "images_jpeg": ex["steps/observation/image_0"][1],  # list[T] bytes
        "state": state, "action": act, "length": T,
    }


def download_shard(idx: int, dest_dir: str, split: str = "train",
                   retries: int = 3) -> str:
    """Download one shard with retry; verify size>0. Caller deletes."""
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, f"shard-{split}-{idx:05d}.tfrecord")
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    url = shard_url(idx, split)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "loop-latent/phase2"})
            tmp = path + ".part"
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            assert os.path.getsize(tmp) > 1_000_000, "shard too small"
            os.replace(tmp, path)
            return path
        except Exception as e:
            print(f"shard {idx} attempt {attempt} failed: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise IOError(f"shard {idx} download failed after {retries} retries")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
