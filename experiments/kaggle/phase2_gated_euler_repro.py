"""Phase 2 gated+euler reproduction (Kaggle interactive T4, NO commit).

Seed0 signal: gated euler R16 best 1.082 attractor grad_peak 1.2 vs
gated none R16 final 11.93 grad_peak 1.89M; gated none R4 1.110 beats
euler R4 1.151; add euler R16 still collapses 1.258.

Runs (18): gated euler R{2,4,8,16}x3 seeds (12)
           add   euler R16x3 seeds control (3)
           gated none  R8x3 seeds crossover probe (3)
4000 steps batch64 lambda=0, reuse working bridge cache, done.json resume.

Gate curve: gate is ONE learnable scalar sigmoid(gate_logit), shared
across rounds/tokens/batch, input-independent => g(r) constant in r by
construction. Recorded per run anyway (gate_curve/gate_value/effective
step g/R) so the mechanism claim is checked, not assumed: braking, if
present, is global learned damping x 1/R, not per-round closing.

Pre-registered verdicts:
  REPRODUCED: gated euler R16 best mean < gated euler R2 best mean
    (diff > pooled seed std) AND no collapse in 3 seeds AND
    final mean < floor. Else NOT REPRODUCED / partial, report numbers.
  CROSSOVER (1/R necessity): compare gated none vs euler best at
    R4 (seed0 prior: none better), R8 (this run, 3 seeds both arms?
    euler R8 from main matrix), R16 (seed0 prior: euler better).
    Crossover R* = smallest R where euler best mean < none best mean
    by > pooled std. R8 none vs euler decides whether R*<=8 or =16.
    Note R4/R16 none arms are seed0 only from ablation; crossover at
    R8 is the 3-seed test, endpoints are priors.
"""
import glob, json, os, statistics, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS, BATCH = 4000, 64
RUNS = ([("gated", r, s, "euler") for r in (2, 4, 8, 16) for s in range(3)]
        + [("add", 16, s, "euler") for s in range(3)]
        + [("gated", 8, s, "none") for s in range(3)])

def agg(vals):
    return {"mean": statistics.mean(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "vals": vals}

def main():
    cache = os.path.join(ROOT, "data/cache/bridge")
    assert os.path.exists(os.path.join(cache, "bridge_manifest.json")), \
        "bridge cache missing: restore, do NOT re-preencode"
    print(f"PHASE2_GATED_EULER_REPRO {len(RUNS)} runs", flush=True)
    t0 = time.time()
    for i, (u, r, s, m) in enumerate(RUNS):
        out = os.path.join(ROOT, f"runs/phase2repro-{u}-pre-r{r}-s{s}-{m}")
        if os.path.exists(os.path.join(out, "done.json")):
            print(f"[{i+1}/{len(RUNS)}] skip {out}", flush=True); continue
        cmd = [sys.executable, os.path.join(ROOT, "train_phase2.py"),
               "--update", u, "--norm", "pre", "--rounds", str(r),
               "--seed", str(s), "--steps", str(STEPS), "--batch", str(BATCH),
               "--step-mode", m, "--out", out]
        print(f"[{i+1}/{len(RUNS)}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
    summary = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/phase2repro-*/result.json"))):
        d = json.load(open(f)); c = d["config"]
        summary.append({"run": os.path.basename(os.path.dirname(f)),
            "update": c["update"], "rounds": c["rounds"], "seed": c["seed"],
            "step_mode": d["step_mode"], "best_val_loss": d["best_val_loss"],
            "final_val_loss": d["final_val_loss"],
            "zero_velocity_floor": d["zero_velocity_floor"],
            "std_v_target": d["std_v_target"],
            "dynamics_class": d["dynamics_class"],
            "grad_norm_peak": d["grad_norm_peak"],
            "fp16_overflow_steps": d["fp16_overflow_steps"],
            "nonfinite": [d["loss_nonfinite_steps"], d["grad_nonfinite_steps"],
                          d["trace_nonfinite_steps"]],
            "gate_value": d.get("gate_value"), "gate_curve": d.get("gate_curve"),
            "effective_step": d.get("effective_step"),
            "config_hash": d["config_hash"], "code_hash": d["code_hash"]})
    groups = {}
    for s in summary:
        k = f"{s['update']}-{s['step_mode']}-r{s['rounds']}"
        groups.setdefault(k, []).append(s)
    table = {k: {"best": agg([x["best_val_loss"] for x in v]),
                 "final": agg([x["final_val_loss"] for x in v]),
                 "floor": agg([x["zero_velocity_floor"] for x in v]),
                 "std_v_target": agg([x["std_v_target"] for x in v]),
                 "dynamics": [x["dynamics_class"] for x in v],
                 "gate_value": agg([x["gate_value"] for x in v]) if v[0]["gate_value"] is not None else None,
                 "gate_curves": [x["gate_curve"] for x in v]}
             for k, v in sorted(groups.items())}
    # verdicts
    verdict = "INCOMPLETE"
    if "gated-euler-r16" in table and "gated-euler-r2" in table:
        a, b = table["gated-euler-r16"], table["gated-euler-r2"]
        pooled = (a["best"]["std"]**2 + b["best"]["std"]**2) ** .5
        ok = (b["best"]["mean"] - a["best"]["mean"] > pooled
              and "collapse" not in a["dynamics"]
              and a["final"]["mean"] < a["floor"]["mean"])
        verdict = ("REPRODUCED" if ok else "NOT REPRODUCED/PARTIAL") + \
            f": gated euler R16 best {a['best']['mean']:.4f}+-{a['best']['std']:.4f} vs R2 {b['best']['mean']:.4f}+-{b['best']['std']:.4f} dyn {a['dynamics']}"
    crossover = "INCOMPLETE"
    if "gated-none-r8" in table and "gated-euler-r8" in table:
        n, e = table["gated-none-r8"], table["gated-euler-r8"]
        pooled = (n["best"]["std"]**2 + e["best"]["std"]**2) ** .5
        diff = n["best"]["mean"] - e["best"]["mean"]
        crossover = (f"R8 none {n['best']['mean']:.4f}+-{n['best']['std']:.4f} vs euler {e['best']['mean']:.4f}+-{e['best']['std']:.4f} diff {diff:+.4f} pooled {pooled:.4f}: "
                     + ("euler already necessary at R8 (R*<=8)" if diff > pooled else
                        "none still >= euler at R8 (R* in (8,16])" if diff < -pooled else
                        "R8 tie within noise (R* near 8)"))
    out = {"matrix": "phase2_gated_euler_repro", "runs": summary, "table": table,
           "verdict": verdict, "crossover": crossover,
           "mixed_code_versions": len({s["code_hash"] for s in summary}) > 1,
           "seconds": time.time() - t0}
    json.dump(out, open(os.path.join(ROOT, "runs/phase2_repro_summary.json"), "w"), indent=1)
    for k, v in table.items():
        print(f"{k}: best {v['best']['mean']:.4f}+-{v['best']['std']:.4f} "
              f"final {v['final']['mean']:.4f}+-{v['final']['std']:.4f} "
              f"floor {v['floor']['mean']:.4f} std_v {v['std_v_target']['mean']:.4f} "
              f"dyn {v['dynamics']} gate {v['gate_value']}", flush=True)
        for gc in v["gate_curves"]:
            print(f"  g(r) {['%.4f' % x for x in gc] if gc else gc}", flush=True)
    print("VERDICT", verdict, flush=True)
    print("CROSSOVER", crossover, flush=True)
    print("PHASE2_REPRO_DONE", len(summary), "runs", flush=True)

if __name__ == "__main__":
    main()
