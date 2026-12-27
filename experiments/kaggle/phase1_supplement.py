"""Kaggle INTERACTIVE Phase 1 supplement: add+pre & gated+pre R in {1,2}
x 3 seeds = 12 runs (loop-gain origin), lambda=0, 1500 steps/run,
done.json resume. Also backfills probe R2 for existing 24 Phase 1 runs
from their checkpoint.pt in runs/ (Kaggle /kaggle/working) if present.
Interactive T4 only; background commit FORBIDDEN.
Notebook cell:
    %cd /kaggle/working/loop-latent   (after copying new zip over, KEEP runs/)
    !python kaggle/phase1_supplement.py
    !python analyze_phase1.py --runs runs --out runs/phase1_report.md
Timing estimate: R1/R2 step < R4 measured 16.8ms; 12x1500 steps
~= 3-5 min + probe backfill 24 checkpoints (val forward only) ~1-2 min.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = [("add", "pre"), ("gated", "pre")]; ROUNDS = [1, 2]; SEEDS = [0, 1, 2]
STEPS = int(os.environ.get("PHASE1_STEPS", "1500"))
LIMIT = int(os.environ.get("PHASE1_LIMIT", "0"))

def main():
    t0 = time.time(); n = 0; total = len(CONFIGS) * len(ROUNDS) * len(SEEDS)
    for update, norm in CONFIGS:
        for rounds in ROUNDS:
            for seed in SEEDS:
                tag = f"phase1-{update}-{norm}-r{rounds}-s{seed}"
                out = os.path.join(ROOT, "runs", tag); n += 1
                if LIMIT and n > LIMIT:
                    print(f"LIMIT {LIMIT} reached (local test)"); return
                if os.path.exists(os.path.join(out, "done.json")):
                    print(f"[{n}/{total}] SKIP {tag}", flush=True); continue
                cmd = [sys.executable, "train_phase0.py", "--update", update,
                       "--norm", norm, "--rounds", str(rounds),
                       "--steps", str(STEPS), "--batch", "32",
                       "--dyn-weight", "0", "--seed", str(seed), "--out", out]
                print(f"[{n}/{total}] RUN {' '.join(cmd)}", flush=True)
                rc = subprocess.run(cmd, cwd=ROOT).returncode
                if rc != 0:
                    print(f"FAILED {tag} rc={rc}; resume by re-running"); sys.exit(rc)
                r = json.load(open(os.path.join(out, "result.json")))
                assert r["final_val"].get("probe_r2"), f"probe empty {tag}"
                print(f"  {tag} best {r['best_val_loss']:.4f} final "
                      f"{r['final_val_loss']:.4f} probe_pos_r0 "
                      f"{r['final_val']['probe_r2']['position'][0]:.3f}", flush=True)
    # probe backfill for the original 24 runs from checkpoints
    rc = subprocess.run([sys.executable, "backfill_probe.py", "--runs",
                         os.path.join(ROOT, "runs")], cwd=ROOT).returncode
    print(f"SUPPLEMENT_DONE wall {time.time()-t0:.0f}s backfill_rc={rc}", flush=True)

if __name__ == "__main__":
    main()
