"""Phase 2 fixed-eta control (Kaggle interactive T4, NO commit).

Question: is the hero just small step 1/(c*R), or the learnable gate?
gated+euler: R8 best 1.093+-0.005, g~0.123, eff step g/R~0.015;
             R16 best 1.106, g~0.14, eff step ~0.009.
add+euler R16 collapses (1.289, eff step 1/16=0.0625, ~7x larger).

Runs (6): add + fixed eta, NO learnable gate, h += eta*F(h)
  R8  eta=0.015 x3 seeds;  R16 eta=0.009 x3 seeds.
eta is TOTAL per-round step, NOT divided by R again.
4000 steps batch64 lambda=0, reuse bridge cache, done.json resume.

CORRECTION to the allocation-variance hypothesis: the gate is ONE
scalar shared across rounds/tokens/batch, input-independent. There is
NO per-sample/per-channel gate variance to be a moat. If fixed eta
fails, the only candidate mechanisms are (a) learnability itself:
g adapts over training (init 0.5 -> ~0.12, so early training runs at
larger step, late at small), i.e. an implicit step-size schedule;
(b) co-adaptation of F's scale with g. Not allocation.

Pre-registered verdict:
  SMALL STEP IS HERO: fixed R8 best mean within pooled std of 1.093
    AND |diff| < 0.02 AND no collapse AND final < floor.
  LEARNABLE GATE MATTERS: fixed R8 collapse in >=1 seed OR best mean
    worse than 1.093 by > pooled std and > 0.02.
  Else PARTIAL, report numbers. R16 judged same way vs 1.106.
Bridge floor/std_v printed per run (expect floor 1.895, std_v 1.3765).
"""
import glob, json, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS, BATCH = 4000, 64
RUNS = [(8, 0.015, s) for s in range(3)] + [(16, 0.009, s) for s in range(3)]
REF = {8: (1.0932, 0.0045), 16: (1.1056, 0.0247)}  # gated+euler best

def agg(v):
    return {"mean": statistics.mean(v),
            "std": statistics.pstdev(v) if len(v) > 1 else 0.0, "vals": v}

def main():
    cache = os.path.join(ROOT, "data/cache/bridge")
    assert os.path.exists(os.path.join(cache, "bridge_manifest.json")), \
        "bridge cache missing: restore, do NOT re-preencode"
    print(f"PHASE2_FIXED_ETA {len(RUNS)} runs", flush=True)
    t0 = time.time()
    for i, (r, eta, s) in enumerate(RUNS):
        out = os.path.join(ROOT, f"runs/phase2fixed-add-pre-r{r}-s{s}-eta{eta}")
        if os.path.exists(os.path.join(out, "done.json")):
            print(f"[{i+1}/{len(RUNS)}] skip {out}", flush=True); continue
        cmd = [sys.executable, os.path.join(ROOT, "train_phase2.py"),
               "--update", "add", "--norm", "pre", "--rounds", str(r),
               "--seed", str(s), "--steps", str(STEPS), "--batch", str(BATCH),
               "--step-mode", "fixed", "--eta", str(eta), "--out", out]
        print(f"[{i+1}/{len(RUNS)}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
    summary = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/phase2fixed-*/result.json"))):
        d = json.load(open(f)); c = d["config"]
        summary.append({"run": os.path.basename(os.path.dirname(f)),
            "rounds": c["rounds"], "seed": c["seed"], "eta": d.get("eta"),
            "step_scale": d["step_scale"],
            "best_val_loss": d["best_val_loss"],
            "final_val_loss": d["final_val_loss"],
            "zero_velocity_floor": d["zero_velocity_floor"],
            "std_v_target": d["std_v_target"],
            "dynamics_class": d["dynamics_class"],
            "grad_norm_peak": d["grad_norm_peak"],
            "fp16_overflow_steps": d["fp16_overflow_steps"],
            "nonfinite": [d["loss_nonfinite_steps"], d["grad_nonfinite_steps"],
                          d["trace_nonfinite_steps"]],
            "config_hash": d["config_hash"], "code_hash": d["code_hash"]})
    table = {}
    for r in (8, 16):
        v = [x for x in summary if x["rounds"] == r]
        if v:
            table[f"add-fixed-r{r}"] = {
                "eta": v[0]["eta"], "best": agg([x["best_val_loss"] for x in v]),
                "final": agg([x["final_val_loss"] for x in v]),
                "floor": agg([x["zero_velocity_floor"] for x in v]),
                "std_v_target": agg([x["std_v_target"] for x in v]),
                "dynamics": [x["dynamics_class"] for x in v],
                "grad_peak": [x["grad_norm_peak"] for x in v]}
    verdicts = {}
    for r in (8, 16):
        k = f"add-fixed-r{r}"
        if k not in table:
            verdicts[k] = "INCOMPLETE"; continue
        t, (rm, rs) = table[k], REF[r]
        pooled = (t["best"]["std"]**2 + rs**2) ** .5
        diff = t["best"]["mean"] - rm
        if "collapse" in t["dynamics"] or (diff > pooled and diff > 0.02):
            v = "LEARNABLE GATE MATTERS"
        elif abs(diff) <= pooled and abs(diff) < 0.02 and t["final"]["mean"] < t["floor"]["mean"]:
            v = "SMALL STEP IS HERO"
        else:
            v = "PARTIAL"
        verdicts[k] = (f"{v}: fixed R{r} eta={t['eta']} best "
            f"{t['best']['mean']:.4f}+-{t['best']['std']:.4f} vs gated+euler "
            f"{rm:.4f}+-{rs:.4f} diff {diff:+.4f} pooled {pooled:.4f} "
            f"dyn {t['dynamics']}")
    out = {"matrix": "phase2_fixed_eta", "runs": summary, "table": table,
           "verdicts": verdicts,
           "mixed_code_versions": len({s["code_hash"] for s in summary}) > 1,
           "seconds": time.time() - t0}
    json.dump(out, open(os.path.join(ROOT, "runs/phase2_fixed_summary.json"), "w"), indent=1)
    for k, t in sorted(table.items()):
        print(f"{k} eta={t['eta']}: best {t['best']['mean']:.4f}+-{t['best']['std']:.4f} "
              f"final {t['final']['mean']:.4f}+-{t['final']['std']:.4f} "
              f"floor {t['floor']['mean']:.4f} std_v {t['std_v_target']['mean']:.4f} "
              f"dyn {t['dynamics']} grad_peak {t['grad_peak']}", flush=True)
    for k, v in verdicts.items():
        print("VERDICT", k, v, flush=True)
    print("PHASE2_FIXED_DONE", len(summary), "runs", flush=True)

if __name__ == "__main__":
    main()
