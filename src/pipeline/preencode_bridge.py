"""Phase 2 pre-encode: BridgeData V2 subset -> frozen Qwen latent cache.

Stream strided shards -> keep has_language episodes -> encode image_0
frames at window starts (stride 2, chunk 8) with frozen vision tower
(128x128) -> encode instructions with frozen text tower -> cache.
Shard deleted after encoding; resumable via manifest (done shards
skipped, cache rebuilt from per-shard .npz parts).

Cache layout (data/cache/bridge/):
  parts/shard-XXXXX.npz   per-shard latents/actions/states/lang
  bridge_latents_fp16.npy [N_frames,1024] fp16 (window-start frames)
  bridge_lang_fp16.npy    [N_episodes,1024] fp16 Qwen text latent
  bridge_lang512_fp16.npy [N_episodes,512]  provided embedding (ablation)
  bridge_windows.npz      frame_row, episode_row, t, action_chunk
                          [N_windows,8,7] f32, state [N_windows,7] f32
  bridge_manifest.json    episodes, split seed, shard list, hashes,
                          counts, encoder config, license note
Split: episode-level, seed 0 fixed across run seeds, val_frac 0.12.
Windows never cross episodes (asserted in tests).

Sizing (target 8192 labeled episodes, estimates labeled in PHASE2.md):
  shards ~228 strided, download ~26GB total streamed (peak 1 shard),
  frames ~8192*15=123k, latent cache ~250MB fp16. Fits Kaggle working.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.bridge_rlds import (download_shard, episode_from_example,
                                  iter_records, parse_example,
                                  shards_for_labeled, strided_shards)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK, STRIDE, IMG = 8, 2, 128


def window_starts(length: int, chunk: int = CHUNK, stride: int = STRIDE):
    return list(range(0, length - chunk + 1, stride))


def encode_shard(path, vision, batch=64):
    """One tfrecord shard -> dict of arrays for labeled episodes."""
    from PIL import Image
    eps = []
    for data in iter_records(path):
        ep = episode_from_example(parse_example(data))
        if ep["has_language"] and ep["language"] and ep["length"] >= CHUNK:
            eps.append(ep)
    frames, frame_ep, frame_t = [], [], []
    for ei, ep in enumerate(eps):
        for t in window_starts(ep["length"]):
            img = Image.open(io.BytesIO(ep["images_jpeg"][t])).convert("RGB")
            frames.append(np.asarray(img.resize((IMG, IMG))))
            frame_ep.append(ei); frame_t.append(t)
    lat = []
    for i in range(0, len(frames), batch):
        lat.append(vision.encode_frames(np.stack(frames[i:i + batch])).numpy())
    lat = np.vstack(lat).astype(np.float16) if lat else np.zeros((0, 1024), np.float16)
    return {
        "latents": lat,
        "frame_ep": np.asarray(frame_ep, np.int32),
        "frame_t": np.asarray(frame_t, np.int32),
        "episode_ids": np.asarray([e["episode_id"] for e in eps], np.int64),
        "languages": np.asarray([e["language"] for e in eps]),
        "lang512": np.stack([e["language_embedding512"] for e in eps]).astype(np.float16)
                   if eps else np.zeros((0, 512), np.float16),
        "actions": np.stack([e["action"][t:t + CHUNK]
                             for e in eps for t in window_starts(e["length"])]).astype(np.float32)
                   if eps else np.zeros((0, CHUNK, 7), np.float32),
        "states": np.stack([e["state"][t]
                            for e in eps for t in window_starts(e["length"])]).astype(np.float32)
                  if eps else np.zeros((0, 7), np.float32),
        "lengths": np.asarray([e["length"] for e in eps], np.int32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-labeled", type=int, default=8192)
    ap.add_argument("--out", default=os.path.join(ROOT, "data/cache/bridge"))
    ap.add_argument("--weights", default=None, help="Qwen weights dir")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--local-shard", default=None,
                    help="encode one local tfrecord only (validation)")
    cfg = ap.parse_args()
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if cfg.device == "auto" else cfg.device
    parts = os.path.join(cfg.out, "parts")
    os.makedirs(parts, exist_ok=True)

    if cfg.local_shard:
        shard_ids, local = [-1], { -1: cfg.local_shard }
    else:
        n = shards_for_labeled(cfg.target_labeled)
        if cfg.max_shards:
            n = min(n, cfg.max_shards)
        shard_ids, local = strided_shards(n), {}
    print(f"shards {len(shard_ids)} device {device} out {cfg.out}", flush=True)

    from model.qwen_encoder import QwenVisionEncoder
    vision = QwenVisionEncoder(path=cfg.weights, device=device,
                               dtype=torch.float16 if device == "cuda"
                               else torch.float32, image_size=IMG)
    total_eps, t0 = 0, time.time()
    for si, idx in enumerate(shard_ids):
        part = os.path.join(parts, f"shard-{idx:05d}.npz")
        if os.path.exists(part):
            d = np.load(part, allow_pickle=False)
            total_eps += len(d["episode_ids"])
            print(f"[{si+1}/{len(shard_ids)}] shard {idx} cached "
                  f"eps_total {total_eps}", flush=True)
            continue
        path = local.get(idx) or download_shard(idx, os.path.join(cfg.out, "tmp"))
        try:
            arr = encode_shard(path, vision)
        finally:
            if idx not in local and os.path.exists(path):
                os.remove(path)          # stream: never keep raw shards
        np.savez_compressed(part, **arr)
        total_eps += len(arr["episode_ids"])
        print(f"[{si+1}/{len(shard_ids)}] shard {idx} labeled "
              f"{len(arr['episode_ids'])} eps_total {total_eps} "
              f"frames {len(arr['latents'])} elapsed {time.time()-t0:.0f}s",
              flush=True)
        if total_eps >= cfg.target_labeled and not cfg.local_shard:
            print("target reached, stopping shard stream", flush=True)
            break
    del vision
    if device == "cuda":
        torch.cuda.empty_cache()

    # ---- merge parts, language encode, split, manifest ----
    part_files = sorted(f for f in os.listdir(parts) if f.endswith(".npz"))
    lat, lang512, langs, ep_ids = [], [], [], []
    frame_row, ep_row, win_t, actions, states = [], [], [], [], []
    row = erow = 0
    for pf in part_files:
        d = np.load(os.path.join(parts, pf), allow_pickle=False)
        lat.append(d["latents"]); lang512.append(d["lang512"])
        langs.extend(d["languages"].tolist()); ep_ids.extend(d["episode_ids"].tolist())
        frame_row.extend((d["frame_ep"] * 0 + np.arange(len(d["latents"])) + row).tolist())
        ep_row.extend((d["frame_ep"] + erow).tolist())
        win_t.extend(d["frame_t"].tolist())
        actions.append(d["actions"]); states.append(d["states"])
        row += len(d["latents"]); erow += len(d["episode_ids"])
    lat = np.vstack(lat); actions = np.vstack(actions); states = np.vstack(states)
    # cap episodes at target (deterministic: shard order as streamed)
    if len(ep_ids) > cfg.target_labeled and not cfg.local_shard:
        keep_ep = cfg.target_labeled
        keep_win = np.asarray(ep_row) < keep_ep
        lat, actions, states = lat[keep_win], actions[keep_win], states[keep_win]
        frame_row = list(range(len(lat)))
        ep_row = np.asarray(ep_row)[keep_win].tolist()
        win_t = np.asarray(win_t)[keep_win].tolist()
        langs, ep_ids = langs[:keep_ep], ep_ids[:keep_ep]
        lang512 = np.vstack(lang512)[:keep_ep]
    else:
        lang512 = np.vstack(lang512)
    print(f"merged episodes {len(ep_ids)} windows {len(actions)} "
          f"latents {lat.shape}", flush=True)

    from model.lang_encoder import QwenTextEncoder
    text_enc = QwenTextEncoder(path=cfg.weights, device=device,
                               dtype=torch.float16 if device == "cuda"
                               else torch.bfloat16)
    lang_lat = []
    for i in range(0, len(langs), 64):
        lang_lat.append(text_enc.encode_texts(langs[i:i + 64]).numpy())
    lang_lat = np.vstack(lang_lat).astype(np.float16)
    del text_enc

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ep_ids))
    n_val = max(1, int(round(0.12 * len(ep_ids))))
    val_eps = sorted(perm[:n_val].tolist())
    np.save(os.path.join(cfg.out, "bridge_latents_fp16.npy"), lat)
    np.save(os.path.join(cfg.out, "bridge_lang_fp16.npy"), lang_lat)
    np.save(os.path.join(cfg.out, "bridge_lang512_fp16.npy"), lang512)
    np.savez_compressed(os.path.join(cfg.out, "bridge_windows.npz"),
                        frame_row=np.asarray(frame_row, np.int64),
                        episode_row=np.asarray(ep_row, np.int64),
                        t=np.asarray(win_t, np.int32),
                        action_chunk=actions, state=states)
    manifest = {
        "dataset": "BridgeData V2 (OXE RLDS bridge_data_v2/0.0.1)",
        "license": "CC BY 4.0 (data); attribute Walke et al. 2023",
        "episodes": len(ep_ids), "windows": int(len(actions)),
        "chunk": CHUNK, "stride": STRIDE, "image_size": IMG,
        "encoder": "Qwen3.5-0.8B frozen vision (mean-pool) + frozen text (mean-pool)",
        "split": {"seed": 0, "val_frac": 0.12, "val_episode_rows": val_eps},
        "episode_ids": [int(x) for x in ep_ids],
        "languages_sample": langs[:10],
        "shard_parts": part_files,
        "latent_std": float(lat.astype(np.float32).std()),
        "lang_latent_std": float(lang_lat.astype(np.float32).std()),
    }
    with open(os.path.join(cfg.out, "bridge_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    # Phase 3: full instruction texts for real token sequences
    with open(os.path.join(cfg.out, "bridge_languages.json"), "w") as f:
        json.dump(langs, f, ensure_ascii=False)
    print("PREENCODE_DONE", json.dumps({k: manifest[k] for k in
          ["episodes", "windows", "latent_std", "lang_latent_std"]}), flush=True)


if __name__ == "__main__":
    main()
