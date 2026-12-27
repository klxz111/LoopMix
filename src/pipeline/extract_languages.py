"""Extract full Bridge instruction texts -> bridge_languages.json.

Phase 3 needs real language token sequences; Phase 2 cache merged
files only kept mean-pool latents + 10 sample texts in manifest.
Recovery paths:
  1. parts/*.npz present (Kaggle Version 2 output / working cache):
     each part stores 'languages' full texts. Concatenate in sorted
     part order, cap to manifest episodes (same merge as preencode).
     Seconds, no download.
  2. --restream: parts lost. Re-download the same strided shards
     (218 shards, ~25.8GB streamed, peak 1 shard), parse ONLY
     language/episode_id (no vision encoding), delete shard.
     Estimate: download-bound; Phase 2 full preencode was 1383s for
     218 shards incl. encoding, so text-only <= ~23min at same
     bandwidth (estimate, bandwidth-dependent).
Also patch going forward: preencode_bridge.py now writes
bridge_languages.json at merge time (see PHASE3.md).
"""
from __future__ import annotations

import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def from_parts(cache):
    manifest = json.load(open(os.path.join(cache, "bridge_manifest.json")))
    parts = os.path.join(cache, "parts")
    langs = []
    for pf in sorted(f for f in os.listdir(parts) if f.endswith(".npz")):
        d = np.load(os.path.join(parts, pf), allow_pickle=False)
        langs.extend(d["languages"].tolist())
    langs = langs[:manifest["episodes"]]
    assert len(langs) == manifest["episodes"], \
        f"{len(langs)} != {manifest['episodes']}"
    return langs


def restream(cache, target=8192):
    from pipeline.bridge_rlds import (download_shard, episode_from_example,
                                      iter_records, parse_example,
                                      shards_for_labeled, strided_shards)
    shard_ids = strided_shards(shards_for_labeled(target))
    langs, t0 = [], time.time()
    for si, idx in enumerate(shard_ids):
        path = download_shard(idx, os.path.join(cache, "tmp"))
        try:
            for data in iter_records(path):
                ep = episode_from_example(parse_example(data))
                if ep["has_language"] and ep["language"] \
                        and ep["length"] >= 8:
                    langs.append(ep["language"])
        finally:
            if os.path.exists(path):
                os.remove(path)
        print(f"[{si+1}/{len(shard_ids)}] shard {idx} langs {len(langs)} "
              f"elapsed {time.time()-t0:.0f}s", flush=True)
        if len(langs) >= target:
            break
    return langs[:target]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "data/cache/bridge"))
    ap.add_argument("--restream", action="store_true")
    cfg = ap.parse_args()
    langs = restream(cfg.cache) if cfg.restream else from_parts(cfg.cache)
    out = os.path.join(cfg.cache, "bridge_languages.json")
    with open(out, "w") as f:
        json.dump(langs, f, ensure_ascii=False)
    print(f"WROTE {out} n={len(langs)} sample={langs[:3]}", flush=True)


if __name__ == "__main__":
    main()
