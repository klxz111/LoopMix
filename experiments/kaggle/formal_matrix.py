"""Formal matrix on Kaggle: 12 configs x rounds {1,2,4,8,16} x PushT real data.

Resume-safe: each (update,norm,rounds) writes runs/<tag>/done.json; rerunning
skips finished cells. Quota guard: stops starting new cells after
--budget-hours (default 9.5h < 12h session cap), leaving state resumable.
Results -> /kaggle/working/matrix_summary.json (or ./matrix_summary.json local).

Encoder note: default frozen random-projection placeholder (dim 128).
--dim 1024 matches Qwen3.5-0.8B hidden/vision-out size; swapping in the real
vision tower is a separate step (weights ~1.77GB, see weights/README).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time

UPDATES = ["add", "replace", "gated", "mix"]
NORMS = ["pre", "post", "reset"]
ROUNDS = [1, 2, 4, 8, 16]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--budget-hours", type=float, default=9.5)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--dry-run", action="store_true")
    cfg = ap.parse_args()
    out_root = "/kaggle/working" if os.path.isdir("/kaggle/working") else cfg.root
    t0 = time.time(); summary = []
    cells = [(u, n, r) for u in UPDATES for n in NORMS for r in ROUNDS]
    print(f"cells {len(cells)} steps/cell {cfg.steps} dim {cfg.dim} budget {cfg.budget_hours}h")
    for u, n, r in cells:
        tag = f"{u}-{n}-r{r}"
        run_dir = os.path.join(out_root, "runs", f"matrix-{tag}")
        done = os.path.join(run_dir, "done.json")
        if os.path.exists(done):
            summary.append(json.load(open(done))); print(f"skip {tag} (done)"); continue
        if (time.time() - t0) / 3600 > cfg.budget_hours:
            print(f"BUDGET STOP before {tag}; rerun to resume"); break
        cmd = [sys.executable, os.path.join(cfg.root, "train_real.py"),
               "--update", u, "--norm", n, "--rounds", str(r),
               "--steps", str(cfg.steps), "--dim", str(cfg.dim),
               "--batch", str(cfg.batch), "--out", run_dir]
        print("RUN", " ".join(cmd), flush=True)
        if cfg.dry_run:
            continue
        t1 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        rec = {"tag": tag, "update": u, "norm": n, "rounds": r,
               "returncode": p.returncode, "seconds": round(time.time()-t1, 1),
               "result_line": tail}
        os.makedirs(run_dir, exist_ok=True)
        if p.returncode == 0:
            json.dump(rec, open(done, "w"))
        summary.append(rec); print(rec, flush=True)
    sp = os.path.join(out_root, "matrix_summary.json")
    if not cfg.dry_run:
        json.dump(summary, open(sp, "w"), indent=1)
    print(f"summary {len(summary)} cells -> {sp}; elapsed {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
