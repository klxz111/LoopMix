"""Phase 2 step-size ablation smoke (Kaggle interactive T4, NO commit).

Question (evan 2026-12-26): is Bridge R4/R16 collapse caused by the
unscaled residual step h += F(h) accumulating R times? Only variable:
  none : add h+=F(h)          gated h+=g*F(h)          (original)
  euler: add h+=(1/R)F(h)     gated h+=g*(1/R)F(h)
No slot norm, no grad clip, lambda=0, lr/steps/batch identical to
Phase 2 matrix (4000 steps, batch 64). add/gated x R{4,16} x seed0,
both arms rerun under identical code/logging (grad peak, inf/NaN,
fp16 overflow) = 8 runs. Reuses working cache; NO re-preencode.
done.json resume per run.

Pre-registered verdict (written before running):
  step-size is the main cause iff euler add R16 final_val_loss is
  finite and < zero_velocity_floor (~1.895) AND dynamics_class ==
  flow AND best_val_loss <= 1.20 (R2 level 1.122 + margin).
  If euler add R16 still collapses (final >= floor, or non-finite,
  or dynamics collapse): step size alone insufficient -> next check
  slot norm / lr. Intermediate (finite, below floor, best > 1.20):
  partial rescue, report as such, then decide on 3 seeds / stacking.
"""
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = [("add", "pre"), ("gated", "pre")]
STEP_MODES = ["none", "euler"]
ROUNDS = [4, 16]
SEEDS = [0]
STEPS, BATCH = 4000, 64


def verdict(summary):
    by = {s["run"]: s for s in summary}
    key = "phase2step-add-pre-r16-s0-euler"
    if key not in by:
        return "INCOMPLETE: euler add R16 missing"
    s = by[key]
    floor = s["zero_velocity_floor"]
    rescued = (s["final_val_loss"] == s["final_val_loss"]  # not NaN
               and s["final_val_loss"] < floor
               and s["dynamics_class"] == "flow")
    if rescued and s["best_val_loss"] <= 1.20:
        return ("STEP-SIZE MAIN CAUSE: euler add R16 rescued to flow, "
                f"best {s['best_val_loss']:.4f} final {s['final_val_loss']:.4f} "
                f"floor {floor:.4f}; consider stacking slot norm/grad clip, "
                "confirm with 3 seeds")
    if rescued:
        return ("PARTIAL RESCUE: euler add R16 finite/flow below floor but "
                f"best {s['best_val_loss']:.4f} > 1.20; decide 3 seeds / stack")
    return ("STEP SIZE ALONE INSUFFICIENT: euler add R16 still collapses "
            f"(best {s['best_val_loss']:.4f} final {s['final_val_loss']:.4f} "
            f"floor {floor:.4f} dyn {s['dynamics_class']}); next slot norm/lr")


def main():
    cache = os.path.join(ROOT, "data/cache/bridge")
    assert os.path.exists(os.path.join(cache, "bridge_manifest.json")), \
        "bridge cache missing in working: do NOT re-preencode, restore cache"
    runs = [(u, n, r, s, m) for (u, n) in CONFIGS for r in ROUNDS
            for s in SEEDS for m in STEP_MODES]
    print(f"PHASE2_STEP_ABLATION {len(runs)} runs steps {STEPS} batch {BATCH}",
          flush=True)
    t0 = time.time()
    for i, (u, n, r, s, m) in enumerate(runs):
        out = os.path.join(ROOT, f"runs/phase2step-{u}-{n}-r{r}-s{s}-{m}")
        if os.path.exists(os.path.join(out, "done.json")):
            print(f"[{i+1}/{len(runs)}] skip done {out}", flush=True)
            continue
        cmd = [sys.executable, os.path.join(ROOT, "train_phase2.py"),
               "--update", u, "--norm", n, "--rounds", str(r),
               "--seed", str(s), "--steps", str(STEPS),
               "--batch", str(BATCH), "--step-mode", m, "--out", out]
        print(f"[{i+1}/{len(runs)}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
    summary = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/phase2step-*/result.json"))):
        with open(f) as fh:
            d = json.load(fh)
        summary.append({
            "run": os.path.basename(os.path.dirname(f)),
            "update": d["config"]["update"], "rounds": d["config"]["rounds"],
            "seed": d["config"]["seed"], "step_mode": d["step_mode"],
            "step_scale": d["step_scale"],
            "best_val_loss": d["best_val_loss"],
            "final_val_loss": d["final_val_loss"],
            "zero_velocity_floor": d["zero_velocity_floor"],
            "std_v_target": d["std_v_target"],
            "dynamics_class": d["dynamics_class"],
            "grad_norm_peak": d["grad_norm_peak"],
            "grad_norm_peak_step": d["grad_norm_peak_step"],
            "loss_nonfinite_steps": d["loss_nonfinite_steps"],
            "grad_nonfinite_steps": d["grad_nonfinite_steps"],
            "trace_nonfinite_steps": d["trace_nonfinite_steps"],
            "trace_max_abs_peak": d["trace_max_abs_peak"],
            "fp16_overflow_steps": d["fp16_overflow_steps"],
            "scaler_scale_min": d["scaler_scale_min"],
            "config_hash": d["config_hash"], "code_hash": d["code_hash"],
            "ms_per_step_median": d["ms_per_step_median"]})
    code_hashes = {s["code_hash"] for s in summary}
    out = {"matrix": "phase2_step_ablation_smoke", "runs": summary,
           "code_hashes": sorted(code_hashes),
           "mixed_code_versions": len(code_hashes) > 1,
           "verdict": verdict(summary), "seconds": time.time() - t0}
    with open(os.path.join(ROOT, "runs/phase2_step_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    for s in summary:
        print(f"{s['run']}: best {s['best_val_loss']:.4f} "
              f"final {s['final_val_loss']:.4f} floor {s['zero_velocity_floor']:.4f} "
              f"dyn {s['dynamics_class']} grad_peak {s['grad_norm_peak']:.3g} "
              f"@{s['grad_norm_peak_step']} overflow {s['fp16_overflow_steps']} "
              f"nonfinite L/G/T {s['loss_nonfinite_steps']}/"
              f"{s['grad_nonfinite_steps']}/{s['trace_nonfinite_steps']}",
              flush=True)
    print("VERDICT", out["verdict"], flush=True)
    print("PHASE2_STEP_ABLATION_DONE", len(summary), "runs", flush=True)


if __name__ == "__main__":
    main()
