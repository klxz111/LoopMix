"""Phase3 combined PROBE + FINITE SMOKE (Gemini ruling 2026-12-27).

ONE background run, two segments. No draft interaction.
Segment A probe (20 optimizer steps each, accum1, R8, unified):
  ck in {none, frozen} x batch in {128, 256, 512}  (6 configs)
  Auto-select: peak_gpu_mb <= 12500 AND highest steady samples/s
  (step_times[5:] median, warmup excluded). OOM config recorded
  as failed, probe continues. 512 probed, same selection rule.
Segment B smoke (200 steps, selected ck/batch, accum1, R8):
  unified / split / unified+shuffle-lang, val-every 100,
  eval_max_val 2048 (trainer default).
  Gate: finite (loss_nf=0, unmanaged=0, params_finite,
  skipped<=2/200) + rel_update few-% + language_used + below_floor.
  FAIL => stop, matrix must NOT run.
GPU util: nvidia-smi 1s sampler thread per segment; report steady
mean/p90 excluding first 15% of samples (warmup+load) -- eval
windows are brief at eval2048 and NOT separately excluded
(approximation, stated in summary). Util target 40-70% on T~15
reference impl; primary metrics samples/s, ms/step, peak MB.
Banned: flash-linear-attention, torch.compile, DataParallel.
DDP is matrix-only (torchrun nproc2, see phase3_matrix.py).
done.json/probe.json resumable per config/run.
Prereq: cache incl parts/ or bridge_languages.json; weights present.
"""
import json, os, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
PEAK_LIMIT_MB = 12_500
PROBE_STEPS = 20
SMOKE_STEPS = 200
MAX_SKIPPED_PER_200 = 2


class SmiSampler:
    """nvidia-smi 1s sampler; no-op if binary absent (local CPU)."""

    def __init__(self):
        self.samples = []  # (t, gpu_idx, util, mem_mb)
        self.proc = None
        self.thread = None

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi",
                 "--query-gpu=index,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", "-l", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True)
        except Exception:
            self.proc = None
            return
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 3:
                try:
                    self.samples.append((time.time(), int(parts[0]),
                                         float(parts[1]),
                                         float(parts[2])))
                except ValueError:
                    pass

    def mark(self):
        return time.time()

    def summary(self, t_start, t_end):
        rows = [s for s in self.samples if t_start <= s[0] <= t_end]
        if not rows:
            return {"n": 0, "note": "no nvidia-smi samples"}
        # steady: drop first 15% of the segment (load+warmup)
        cut = t_start + 0.15 * (t_end - t_start)
        steady = [s for s in rows if s[0] >= cut] or rows
        out = {}
        for idx in sorted({s[1] for s in steady}):
            utils = sorted(s[2] for s in steady if s[1] == idx)
            mems = [s[3] for s in steady if s[1] == idx]
            out[f"gpu{idx}"] = {
                "util_mean": sum(utils) / len(utils),
                "util_p90": utils[min(len(utils) - 1,
                                      int(0.9 * len(utils)))],
                "mem_mb_max": max(mems), "n": len(utils)}
        out["n"] = len(rows)
        out["note"] = ("steady=last 85% of segment; eval windows "
                       "not separately excluded")
        return out

    def stop(self):
        if self.proc:
            self.proc.terminate()


def finite_check(r, steps=200):
    try:
        return bool(r["loss_nonfinite_steps"] == 0
                    and r["grad_nonfinite_unmanaged_steps"] == 0
                    and r["params_finite"]
                    and r["skipped_steps"]
                    <= MAX_SKIPPED_PER_200 * steps / 200)
    except KeyError:
        return False


def train_cmd(out, extra, steps, batch, ck, val_every):
    return [sys.executable, os.path.join(ROOT, "train_phase3.py"),
            "--rounds", "8", "--steps", str(steps),
            "--batch", str(batch), "--accum", "1",
            "--grad-checkpoint-mode", ck,
            "--seed", "0", "--val-every", str(val_every),
            "--warmup", "20", "--eval-max-val", "2048",
            "--out", out] + extra


def run_probe(sampler):
    table = []
    for ck in ("none", "frozen"):
        for batch in (128, 256, 512):
            name = f"phase3probe-ck{ck}-b{batch}"
            out = os.path.join(ROOT, "runs", name)
            pj = os.path.join(out, "probe.json")
            t0 = sampler.mark()
            if os.path.exists(pj):
                print(f"PROBE SKIP done ck={ck} batch={batch}",
                      flush=True)
                probe = json.load(open(pj))
                rc = 0
            else:
                cmd = train_cmd(out, ["--gate-mode", "unified",
                                      "--probe-only"],
                                PROBE_STEPS, batch, ck, 100)
                print(" ".join(cmd), flush=True)
                r = subprocess.run(cmd, cwd=ROOT, env=ENV)
                rc = r.returncode
                probe = (json.load(open(pj))
                         if rc == 0 and os.path.exists(pj) else None)
            t1 = sampler.mark()
            util = sampler.summary(t0, t1)
            if probe is None:
                print(f"PROBE FAIL ck={ck} batch={batch} rc={rc} "
                      f"(OOM?) util={util}", flush=True)
                table.append({"ck": ck, "batch": batch, "ok": False,
                              "rc": rc, "util": util})
                continue
            peak = probe["peak_gpu_mem_mb"]
            sps = probe.get("samples_per_sec_steady",
                            probe["samples_per_sec"])
            ok = bool(peak is not None and peak <= PEAK_LIMIT_MB
                      and probe["loss_nonfinite_steps"] == 0
                      and probe["grad_nonfinite_unmanaged_steps"] == 0)
            print(f"PROBE ck={ck} batch={batch} peak_mb={peak:.0f} "
                  f"ms/step_steady="
                  f"{probe.get('ms_per_step_median_steady', probe['ms_per_step_median']):.0f} "
                  f"samples/s_steady={sps:.1f} "
                  f"avg_batch={probe.get('avg_batch')} ok={ok} "
                  f"util={util}", flush=True)
            table.append({"ck": ck, "batch": batch, "ok": ok,
                          "peak_gpu_mem_mb": peak,
                          "ms_per_step_median_steady":
                              probe.get("ms_per_step_median_steady"),
                          "samples_per_sec_steady": sps,
                          "avg_batch": probe.get("avg_batch"),
                          "loss_nf": probe["loss_nonfinite_steps"],
                          "unmanaged":
                              probe["grad_nonfinite_unmanaged_steps"],
                          "skipped": probe["skipped_steps"],
                          "util": util})
    ok_rows = [r for r in table if r["ok"]]
    assert ok_rows, f"PROBE ALL FAIL: {table}"
    best = max(ok_rows, key=lambda r: r["samples_per_sec_steady"])
    print(f"PROBE_TABLE {json.dumps(table)}", flush=True)
    print(f"SELECTED ck={best['ck']} batch={best['batch']} "
          f"samples/s={best['samples_per_sec_steady']:.1f} "
          f"peak_mb={best['peak_gpu_mem_mb']:.0f}", flush=True)
    return best, table


def run_smoke(sampler, ck, batch):
    suffix = f"ck{ck}-b{batch}-ps"
    runs = [(f"phase3smoke-unified-r8-s0-{suffix}",
             ["--gate-mode", "unified"]),
            (f"phase3smoke-split-r8-s0-{suffix}",
             ["--gate-mode", "split"]),
            (f"phase3smoke-unified-shufflelang-r8-s0-{suffix}",
             ["--gate-mode", "unified", "--shuffle-lang"])]
    results, utils = {}, {}
    for name, extra in runs:
        out = os.path.join(ROOT, "runs", name)
        t0 = sampler.mark()
        if os.path.exists(os.path.join(out, "done.json")):
            print(f"SKIP done {name}", flush=True)
        else:
            cmd = train_cmd(out, extra, SMOKE_STEPS, batch, ck, 100)
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT, env=ENV)
        utils[name] = sampler.summary(t0, sampler.mark())
        r = json.load(open(os.path.join(out, "result.json")))
        results[name] = r
        fv = r["final_val"]
        print(f"=== {name} ===")
        print(f"std_v {r['std_v_target']:.4f} "
              f"floor {r['zero_velocity_floor']:.4f}")
        print(f"best_val {r['best_val_loss']:.4f}@{r['best_val_step']} "
              f"final_val {r['final_val_loss']:.4f} (velocity MSE) "
              f"eval_shuffle {r['eval_shuffle_lang_val_loss']:.4f}")
        print(f"grad_peak {r['grad_norm_peak_preclip']:.3f} "
              f"clip {r['clip_steps']} loss_nf "
              f"{r['loss_nonfinite_steps']} managed "
              f"{r['grad_nonfinite_managed_steps']} unmanaged "
              f"{r['grad_nonfinite_unmanaged_steps']} skipped "
              f"{r['skipped_steps']} params_finite {r['params_finite']} "
              f"scaler {r['scaler_init_scale']}->"
              f"{r['scaler_scale_final']} group_nf "
              f"{r['grad_nonfinite_by_group']} frozen "
              f"{r.get('frozen_assert')}")
        print("step0 rel_updates",
              [round(x, 4) for x in r["step0"]["rel_updates"]])
        print(f"g_context {fv['g_context']:.4f} "
              f"g_action {fv['g_action']:.4f} ms/step "
              f"{r['ms_per_step_median']:.0f} peak_mb "
              f"{r['peak_gpu_mem_mb']:.0f} util {utils[name]}",
              flush=True)
    u, sh = results[runs[0][0]], results[runs[2][0]]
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
    return runs, results, utils, checks


def main():
    t0 = time.time()
    cache = os.path.join(ROOT, "data/cache/bridge")
    if not os.path.exists(os.path.join(cache, "bridge_languages.json")):
        subprocess.run([sys.executable,
                        os.path.join(ROOT,
                                     "pipeline/extract_languages.py"),
                        "--cache", cache], check=True, cwd=ROOT)
    sampler = SmiSampler()
    sampler.start()
    try:
        best, table = run_probe(sampler)
        runs, results, utils, checks = run_smoke(
            sampler, best["ck"], best["batch"])
    finally:
        sampler.stop()
    # matrix estimate: 6 runs x 2000 steps at selected batch.
    # Single-card from measured steady ms/step; DDP assumes 1.7x
    # (estimate, allreduce 83M grads; verify in first matrix run).
    ms = best["ms_per_step_median_steady"]
    est_single_h = 6 * 2000 * ms / 1000 / 3600
    est_ddp_h = est_single_h / 1.7
    print(f"MATRIX_ESTIMATE single_h {est_single_h:.2f} "
          f"ddp_h_est {est_ddp_h:.2f} (1.7x assumed) "
          f"steps 2000" + (" REDUCE_TO_1500" if est_ddp_h > 7
                           else ""), flush=True)
    print("SMOKE_CHECKS", json.dumps(checks), flush=True)
    print("SMOKE_GATE", "PASS" if all(checks.values()) else "FAIL",
          f"wall {time.time()-t0:.0f}s", flush=True)
    summary = {"checks": checks, "selected": best, "probe_table": table,
               "matrix_estimate_h": {"single": est_single_h,
                                     "ddp_assumed_1.7x": est_ddp_h},
               "util": utils,
               "runs": {k: {kk: r[kk] for kk in
                            ("best_val_loss", "final_val_loss",
                             "eval_shuffle_lang_val_loss",
                             "zero_velocity_floor", "std_v_target",
                             "grad_norm_peak_preclip",
                             "loss_nonfinite_steps",
                             "grad_nonfinite_managed_steps",
                             "grad_nonfinite_unmanaged_steps",
                             "skipped_steps", "params_finite",
                             "ms_per_step_median", "peak_gpu_mem_mb")}
                        for k, r in results.items()}}
    for fn in ("phase3_probe_smoke_summary.json",
               "phase3_smoke_summary.json"):
        with open(os.path.join(ROOT, "runs", fn), "w") as f:
            json.dump(summary, f, indent=1)
    if not all(checks.values()):
        raise SystemExit("SMOKE_GATE FAIL: matrix must NOT run")


if __name__ == "__main__":
    main()
