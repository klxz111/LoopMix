"""Kaggle INTERACTIVE Phase 0 single-cell smoke (mix+pre, R=4, dim=1024).

Run inside a Kaggle notebook interactive session (GPU T4 x2).
Background commit is FORBIDDEN (queued 60 min, verified 2026-12-26).

Notebook cell:
    import shutil, glob, os
    src = glob.glob('/kaggle/input/**/loop-latent', recursive=True)[0]
    shutil.copytree(src, '/kaggle/working/loop-latent', dirs_exist_ok=True)
    %cd /kaggle/working/loop-latent
    !python kaggle/phase0_smoke.py

Measures: median ms/step, peak GPU memory (fp16 autocast), GPU util
sampled via nvidia-smi during the run, train/val loss. done.json in the
run dir makes re-runs skip a finished cell (resume-safe).
Latents are pre-encoded in the dataset zip; no vision tower / weights
download needed on Kaggle.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "phase0-mix-pre-r4")


def gpu_util_sampler(stop: threading.Event, samples: list):
    while not stop.is_set():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10).stdout.strip()
            samples.append(out.splitlines()[0] if out else "")
        except Exception as e:  # noqa: BLE001
            samples.append(f"err {e}")
        stop.wait(5)


def main():
    if os.path.exists(os.path.join(OUT, "done.json")):
        print("SKIP done.json exists (resume):", OUT)
        print(open(os.path.join(OUT, "result.json")).read()[:2000])
        return
    stop = threading.Event()
    samples: list = []
    th = threading.Thread(target=gpu_util_sampler, args=(stop, samples),
                          daemon=True)
    th.start()
    t0 = time.time()
    cmd = [sys.executable, "train_phase0.py", "--update", "mix",
           "--norm", "pre", "--rounds", "4", "--steps", "300",
           "--batch", "32", "--dyn-weight", "0", "--out", OUT]
    print("RUN", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    stop.set(); th.join(timeout=15)
    print(f"exit={rc} wall={time.time()-t0:.1f}s")
    utils = []
    for s in samples:
        try:
            utils.append(float(s.split(",")[0]))
        except Exception:  # noqa: BLE001
            pass
    if utils:
        print(f"GPU util % samples={len(utils)} mean={sum(utils)/len(utils):.1f} "
              f"max={max(utils):.0f}")
    if rc == 0:
        r = json.load(open(os.path.join(OUT, "result.json")))
        print("PHASE0_SMOKE " + json.dumps({
            k: r[k] for k in ["ms_per_step_median", "peak_gpu_mem_mb",
                              "train_loss_first50", "train_loss_last50",
                              "seconds", "device", "amp_fp16"]})
            + f" val_loss {r['final_val']['val_loss']:.4f}")
        print("anytime_action_mse", r["final_val"]["anytime_action_mse"])
        print("residual_norms", r["final_val"]["residual_norms"])
        print("probe_r2", r["final_val"]["probe_r2"])
    sys.exit(rc)


if __name__ == "__main__":
    main()
