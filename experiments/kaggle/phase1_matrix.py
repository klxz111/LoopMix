"""Kaggle INTERACTIVE Phase 1 minimal falsification matrix (24 runs).

Red lines: lambda=0 locked; interactive T4 only (background commit
FORBIDDEN, queued 60 min verified); done.json resume; no Phase 2
pre-encoding. v1 conclusions void, not referenced.

Matrix: 4 configs (add+pre, replace+post, gated+pre, mix+pre)
        x R in {4,16} x seeds {0,1,2} = 24 runs, 1500 steps/run,
        batch 32, dim 1024 frozen Qwen latents (pre-encoded in zip).
Split: episode-level tr/va/te = 174/25/7 (val expanded from 6 eps),
       windows tr 4746 / va 731; 1500 steps ~= 10.1 epochs.
Each run: train_phase0.py -> runs/phase1-<cfg>-r<R>-s<seed>/
          {result.json, done.json, train.jsonl, checkpoint.pt}
Summary:  runs/phase1_summary.json (all 24 result dicts + config).
Resume:   runs with done.json are skipped; safe to re-run cell.

Notebook cell:
    import shutil, glob
    src = glob.glob('/kaggle/input/**/loop-latent', recursive=True)[0]
    shutil.copytree(src, '/kaggle/working/loop-latent', dirs_exist_ok=True)
    %cd /kaggle/working/loop-latent
    !python kaggle/phase1_matrix.py
    !python analyze_phase1.py --runs runs --out runs/phase1_report.md
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = [("add", "pre"), ("replace", "post"),
           ("gated", "pre"), ("mix", "pre")]
ROUNDS = [4, 16]
SEEDS = [0, 1, 2]
STEPS = int(os.environ.get("PHASE1_STEPS", "1500"))
PREFIX = os.environ.get("PHASE1_TAG_PREFIX", "phase1")
LIMIT = int(os.environ.get("PHASE1_LIMIT", "0"))  # local logic test only


def main():
    runs = []
    t0 = time.time()
    total = len(CONFIGS) * len(ROUNDS) * len(SEEDS)
    done_n = 0
    for update, norm in CONFIGS:
        for rounds in ROUNDS:
            for seed in SEEDS:
                tag = f"{PREFIX}-{update}-{norm}-r{rounds}-s{seed}"
                out = os.path.join(ROOT, "runs", tag)
                done_n += 1
                if LIMIT and done_n > LIMIT:
                    print(f"LIMIT {LIMIT} reached (local test)"); return
                if os.path.exists(os.path.join(out, "done.json")):
                    print(f"[{done_n}/{total}] SKIP {tag} (done.json)",
                          flush=True)
                else:
                    cmd = [sys.executable, "train_phase0.py",
                           "--update", update, "--norm", norm,
                           "--rounds", str(rounds), "--steps", str(STEPS),
                           "--batch", "32", "--dyn-weight", "0",
                           "--seed", str(seed), "--out", out]
                    print(f"[{done_n}/{total}] RUN {' '.join(cmd)}",
                          flush=True)
                    rc = subprocess.run(cmd, cwd=ROOT).returncode
                    if rc != 0:
                        print(f"FAILED {tag} rc={rc}; stopping "
                              f"(resume by re-running)", flush=True)
                        sys.exit(rc)
                with open(os.path.join(out, "result.json")) as f:
                    r = json.load(f)
                r["tag"] = tag
                runs.append(r)
                print(f"  {tag} best_val {r['best_val_loss']:.4f}@{r['best_val_step']} "
                      f"final_val {r['final_val_loss']:.4f} "
                      f"dyn {r['dynamics_class']} "
                      f"{r['ms_per_step_median']:.1f}ms/step", flush=True)
    summary = {"matrix": "phase1", "steps_per_run": STEPS, "batch": 32,
               "dyn_weight": 0.0, "configs": [list(c) for c in CONFIGS],
               "rounds": ROUNDS, "seeds": SEEDS,
               "wall_seconds": time.time() - t0, "runs": runs}
    path = os.path.join(ROOT, "runs", f"{PREFIX}_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"PHASE1_DONE {len(runs)}/{total} runs "
          f"wall {summary['wall_seconds']:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
