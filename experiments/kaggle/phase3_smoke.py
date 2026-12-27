"""Phase 3 SMOKE GATE (interactive T4, NO background commit).

OOM fix first (2026-12-27: batch128 step0 CUDA OOM 14.24/14.56GiB in
reference chunk_gated_delta_rule): memory ladder probe BEFORE gate
runs -- micro-batch 128/64/32 (accum 1/2/4, effective 128) x 2
optimizer steps each, gradient checkpointing + linear chunk16 on.
First config whose peak < 13.5GB is selected for the gate runs; an
OOM probe is caught and the ladder falls through to smaller micro.
Gate runs (done.json resumable, each 200 optimizer steps, effective
batch128, R8):
  1. unified seed0
  2. split seed0
  3. unified seed0 --shuffle-lang (control)
Gate criteria (PHASE3.md; finite redefined 2026-12-27 BEFORE rerun,
PHASE3_FINITE_FIX.md -- old runs grad_nf=7/8/9 still FAIL under the
new definition, this is not a retroactive pass):
  - finite: loss_nf==0 AND grad_nf_unmanaged==0 AND params_finite
    AND skipped_steps<=2 per 200 (scaler-managed overflow skips,
    params untouched; >2 = spike regime, fail even if managed)
  - step0 rel_updates mean in [0.01, 0.30]
  - language actually used: eval_shuffle_val - final_val > 0.02
    on unified run OR shuffle-train final_val > unified final + 0.02
  - best_val < zero_velocity_floor
Only if SMOKE_GATE PASS may the unified vs split R8 x 3 seeds matrix
run (matrix reads selected micro/accum from the summary).
Prereq: cache restored incl parts/ or bridge_languages.json; weights
in weights/Qwen3.5-0.8B.
"""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LADDER = [(128, 1), (64, 2), (32, 4)]  # micro, accum; effective 128
PEAK_LIMIT_MB = 13_500
ENV = {**os.environ,
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


MAX_SKIPPED_PER_200 = 2


def finite_check(r, steps=200):
    """Pre-registered finite verdict for one run result dict.
    Managed scaler-overflow skips (params untouched) are tolerated up
    to 1% of steps; forward nonfinite, unmanaged nonfinite grads, or
    nonfinite params are hard fails. Missing fields (old result.json)
    fail closed."""
    try:
        return bool(
            r["loss_nonfinite_steps"] == 0
            and r["grad_nonfinite_unmanaged_steps"] == 0
            and r["params_finite"]
            and r["skipped_steps"] <= MAX_SKIPPED_PER_200 * steps / 200)
    except KeyError:
        return False


def train_cmd(out, extra, steps, micro, accum):
    return [sys.executable, os.path.join(ROOT, "train_phase3.py"),
            "--rounds", "8", "--steps", str(steps),
            "--batch", str(micro), "--accum", str(accum),
            "--seed", "0", "--val-every", "50", "--warmup", "20",
            "--out", out] + extra


def probe_ladder():
    ladder = []
    for micro, accum in LADDER:
        name = f"phase3probe-b{micro}a{accum}"
        out = os.path.join(ROOT, "runs", name)
        pj = os.path.join(out, "probe.json")
        if os.path.exists(pj):
            probe = json.load(open(pj))
            print(f"PROBE SKIP done micro{micro} accum{accum} "
                  f"peak_mb {probe['peak_gpu_mem_mb']}", flush=True)
        else:
            cmd = train_cmd(out, ["--gate-mode", "unified",
                                  "--probe-only"], 2, micro, accum)
            print(" ".join(cmd), flush=True)
            r = subprocess.run(cmd, cwd=ROOT, env=ENV)
            if r.returncode != 0 or not os.path.exists(pj):
                print(f"PROBE FAIL micro{micro} accum{accum} "
                      f"rc {r.returncode} (OOM?) falling through",
                      flush=True)
                ladder.append({"micro": micro, "accum": accum,
                               "peak_gpu_mem_mb": None, "ok": False})
                continue
            probe = json.load(open(pj))
        peak = probe["peak_gpu_mem_mb"]
        ok = peak is not None and peak < PEAK_LIMIT_MB
        print(f"PROBE micro{micro} accum{accum} peak_mb {peak} "
              f"ms/step {probe['ms_per_step_median']:.0f} ok {ok}",
              flush=True)
        ladder.append({"micro": micro, "accum": accum,
                       "peak_gpu_mem_mb": peak,
                       "ms_per_step_median": probe["ms_per_step_median"],
                       "ok": ok})
        if ok:
            return micro, accum, ladder
    raise SystemExit("MEMORY LADDER FAIL: even micro32 exceeds limit; "
                     "do not run gate, report ladder")


def run_one(name, extra, micro, accum, steps=200):
    out = os.path.join(ROOT, "runs", name)
    done = os.path.join(out, "done.json")
    if os.path.exists(done):
        print(f"SKIP done {name}", flush=True)
    else:
        cmd = train_cmd(out, extra, steps, micro, accum)
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT, env=ENV)
    with open(os.path.join(out, "result.json")) as f:
        return json.load(f)


def report(name, r):
    fv = r["final_val"]
    print(f"=== {name} ===")
    print(f"std_v {r['std_v_target']:.4f} floor {r['zero_velocity_floor']:.4f}")
    print(f"best_val {r['best_val_loss']:.4f}@{r['best_val_step']} "
          f"final_val {r['final_val_loss']:.4f} (velocity MSE) "
          f"eval_shuffle_val {r['eval_shuffle_lang_val_loss']:.4f}")
    print(f"grad_peak_preclip {r['grad_norm_peak_preclip']:.3f} "
          f"clip_steps {r['clip_steps']} loss_nf {r['loss_nonfinite_steps']} "
          f"grad_nf {r['grad_nonfinite_steps']} "
          f"managed {r.get('grad_nonfinite_managed_steps')} "
          f"unmanaged {r.get('grad_nonfinite_unmanaged_steps')} "
          f"skipped {r.get('skipped_steps')} "
          f"overflow {r['fp16_overflow_steps']} "
          f"params_finite {r.get('params_finite')} "
          f"scaler {r.get('scaler_init_scale')}->{r.get('scaler_scale_final')} "
          f"group_nf {r.get('grad_nonfinite_by_group')}")
    print("step0 rel_updates",
          [round(x, 4) for x in r["step0"]["rel_updates"]])
    print("final rel_updates", [round(x, 4) for x in fv["rel_updates"]])
    print(f"g_context {fv['g_context']:.4f} g_action {fv['g_action']:.4f} "
          f"curve_context {[round(x,4) for x in fv['gate_curve_context']]} "
          f"curve_action {[round(x,4) for x in fv['gate_curve_action']]}")
    print(f"ms/step {r['ms_per_step_median']:.0f} "
          f"peak_gpu_mb {r['peak_gpu_mem_mb']}", flush=True)


def main():
    t0 = time.time()
    cache = os.path.join(ROOT, "data/cache/bridge")
    if not os.path.exists(os.path.join(cache, "bridge_languages.json")):
        print("extracting languages from parts...", flush=True)
        subprocess.run([sys.executable,
                        os.path.join(ROOT, "pipeline/extract_languages.py"),
                        "--cache", cache], check=True, cwd=ROOT)
    micro, accum, ladder = probe_ladder()
    print(f"SELECTED micro {micro} accum {accum} "
          f"effective {micro * accum}", flush=True)
    # -ff suffix: finite-fix rerun must NOT skip via old runs' done.json
    suffix = f"b{micro}a{accum}-ff"
    runs = [
        (f"phase3smoke-unified-r8-s0-{suffix}",
         ["--gate-mode", "unified"]),
        (f"phase3smoke-split-r8-s0-{suffix}",
         ["--gate-mode", "split"]),
        (f"phase3smoke-unified-shufflelang-r8-s0-{suffix}",
         ["--gate-mode", "unified", "--shuffle-lang"]),
    ]
    results = {}
    for name, extra in runs:
        results[name] = run_one(name, extra, micro, accum)
        report(name, results[name])
    u = results[runs[0][0]]
    sh = results[runs[2][0]]
    checks = {
        "finite": all(finite_check(r) for r in results.values()),
        "rel_update_few_percent": all(
            0.01 <= sum(r["step0"]["rel_updates"]) / 8 <= 0.30
            for r in results.values()),
        "language_used": (
            u["eval_shuffle_lang_val_loss"] - u["final_val_loss"] > 0.02
            or sh["final_val_loss"] - u["final_val_loss"] > 0.02),
        "below_floor": all(r["best_val_loss"] < r["zero_velocity_floor"]
                           for r in results.values()),
    }
    print("SMOKE_CHECKS", json.dumps(checks), flush=True)
    print("SMOKE_GATE", "PASS" if all(checks.values()) else "FAIL",
          f"wall {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(ROOT, "runs/phase3_smoke_summary.json"), "w") as f:
        json.dump({"checks": checks, "micro_batch": micro,
                   "accum": accum, "effective_batch": micro * accum,
                   "memory_ladder": ladder,
                   "runs": {k: {kk: r[kk] for kk in
                                ("best_val_loss", "final_val_loss",
                                 "eval_shuffle_lang_val_loss",
                                 "zero_velocity_floor", "std_v_target",
                                 "grad_norm_peak_preclip",
                                 "loss_nonfinite_steps",
                                 "grad_nonfinite_steps",
                                 "grad_nonfinite_managed_steps",
                                 "grad_nonfinite_unmanaged_steps",
                                 "skipped_steps", "params_finite",
                                 "scaler_init_scale", "scaler_scale_final",
                                 "ms_per_step_median", "peak_gpu_mem_mb")}
                            for k, r in results.items()}}, f, indent=1)


if __name__ == "__main__":
    main()
