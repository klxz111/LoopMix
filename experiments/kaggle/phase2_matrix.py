"""Phase 2 matrix on Kaggle (interactive T4 only, NO background commit).

Prereq: kaggle/phase2_preencode.py already built data/cache/bridge
(or cache uploaded as private dataset). 18 runs:
  add+pre, gated+pre x R in {2,4,16} x seeds {0,1,2}, lambda=0,
  4000 steps, batch 64. mix/replace excluded (PHASE2.md: mix unstable
  + repair pending slot-norm; replace information washout in Phase 1).
done.json resume per run. Summary -> runs/phase2_summary.json with
config/code hash per run; mixed hashes flagged loudly.
"""
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = [("add", "pre"), ("gated", "pre")]
ROUNDS = [2, 4, 16]
SEEDS = [0, 1, 2]
STEPS, BATCH = 4000, 64


def main():
    cache = os.path.join(ROOT, "data/cache/bridge")
    assert os.path.exists(os.path.join(cache, "bridge_manifest.json")), \
        "bridge cache missing: run kaggle/phase2_preencode.py first"
    runs = [(u, n, r, s) for (u, n) in CONFIGS for r in ROUNDS for s in SEEDS]
    print(f"PHASE2_MATRIX {len(runs)} runs steps {STEPS} batch {BATCH}",
          flush=True)
    t0 = time.time()
    for i, (u, n, r, s) in enumerate(runs):
        out = os.path.join(ROOT, f"runs/phase2-{u}-{n}-r{r}-s{s}")
        if os.path.exists(os.path.join(out, "done.json")):
            print(f"[{i+1}/{len(runs)}] skip done {out}", flush=True)
            continue
        cmd = [sys.executable, os.path.join(ROOT, "train_phase2.py"),
               "--update", u, "--norm", n, "--rounds", str(r),
               "--seed", str(s), "--steps", str(STEPS),
               "--batch", str(BATCH), "--out", out]
        print(f"[{i+1}/{len(runs)}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
    summary = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/phase2-*/result.json"))):
        with open(f) as fh:
            d = json.load(fh)
        summary.append({"run": os.path.basename(os.path.dirname(f)),
                        "best_val_loss": d["best_val_loss"],
                        "final_val_loss": d["final_val_loss"],
                        "zero_velocity_floor": d["zero_velocity_floor"],
                        "dynamics_class": d["dynamics_class"],
                        "config_hash": d["config_hash"],
                        "code_hash": d["code_hash"],
                        "ms_per_step_median": d["ms_per_step_median"]})
    code_hashes = {s["code_hash"] for s in summary}
    out = {"matrix": "phase2", "runs": summary,
           "code_hashes": sorted(code_hashes),
           "mixed_code_versions": len(code_hashes) > 1,
           "seconds": time.time() - t0}
    with open(os.path.join(ROOT, "runs/phase2_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    if out["mixed_code_versions"]:
        print("WARNING mixed code_hash across runs:", code_hashes, flush=True)
    print("PHASE2_MATRIX_DONE", len(summary), "runs", flush=True)


if __name__ == "__main__":
    main()
