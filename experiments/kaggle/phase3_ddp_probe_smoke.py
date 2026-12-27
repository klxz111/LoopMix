"""Phase3 DDP-first PROBE + FINITE SMOKE (2026-12-27).

Why: single-card probe ck{none,frozen} x batch{128,256,512} ALL
OOMed (peak 14739/15360MiB, util mean 7-20%). Root cause found in
code review: device="cuda:0" made device=="cuda" False, so autocast
OFF, gpu-cache OFF, frozen bf16 on T4. Fixed in train_phase3.py
(is_cuda). DDP also halves per-card batch.

Segment A probe (20 steps, R8 unified, accum1):
  DDP torchrun nproc2: ck{none,frozen,all} x eff_batch{128,256,512}
  (per-rank 64/128/256), 9 configs. Select peak<=12.5GB/card AND
  highest steady samples/s (effective). OOM/fail recorded, continue.
  If NO DDP config ok (startup/NCCL fail or all OOM): fallback
  single-card ck=all batch{256,512} probe, reason printed.
Segment B smoke (200 steps, selected mode/ck/eff_batch):
  unified/split/shuffle-lang. DDP winner => smoke DDP, eff batch
  unchanged. Finite gate unchanged. FAIL => matrix must NOT run.
Util: nvidia-smi 1s, both GPUs, steady mean/p90 (drop first 15%),
mem peak over whole segment. Banned: fla, compile, DataParallel.
"""
import json, os, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "NCCL_DEBUG": "WARN"}
PEAK_LIMIT_MB = 12_500
PROBE_STEPS, SMOKE_STEPS = 20, 200
MAX_SKIPPED_PER_200 = 2
PORT = [29631]


class SmiSampler:
    def __init__(self):
        self.samples, self.proc = [], None

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", "-l", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except Exception:
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            p = [x.strip() for x in line.split(",")]
            if len(p) == 3:
                try:
                    self.samples.append((time.time(), int(p[0]),
                                         float(p[1]), float(p[2])))
                except ValueError:
                    pass

    def mark(self):
        return time.time()

    def summary(self, t0, t1):
        rows = [s for s in self.samples if t0 <= s[0] <= t1]
        if not rows:
            return {"n": 0, "note": "no nvidia-smi samples"}
        cut = t0 + 0.15 * (t1 - t0)
        steady = [s for s in rows if s[0] >= cut] or rows
        out = {}
        for idx in sorted({s[1] for s in rows}):
            utils = sorted(s[2] for s in steady if s[1] == idx)
            mems = [s[3] for s in rows if s[1] == idx]  # peak: whole seg
            out[f"gpu{idx}"] = {
                "util_mean": round(sum(utils) / len(utils), 1) if utils else None,
                "util_p90": utils[min(len(utils) - 1, int(0.9 * len(utils)))] if utils else None,
                "mem_mb_max": max(mems) if mems else None,
                "n": len(utils)}
        out["n"] = len(rows)
        out["note"] = "util steady=last85%; mem peak=whole segment"
        return out

    def stop(self):
        if self.proc:
            self.proc.terminate()


def finite_check(r, steps=200):
    try:
        return bool(r["loss_nonfinite_steps"] == 0
                    and r["grad_nonfinite_unmanaged_steps"] == 0
                    and r["params_finite"]
                    and r["skipped_steps"] <= MAX_SKIPPED_PER_200 * steps / 200)
    except KeyError:
        return False


def train_cmd(out, extra, steps, per_rank, ck, val_every, ddp):
    base = [os.path.join(ROOT, "train_phase3.py"),
            "--rounds", "8", "--steps", str(steps),
            "--batch", str(per_rank), "--accum", "1",
            "--grad-checkpoint-mode", ck, "--seed", "0",
            "--val-every", str(val_every), "--warmup", "20",
            "--eval-max-val", "2048", "--eval-batch", "128",
            "--out", out] + extra
    if ddp:
        PORT[0] += 1
        return [sys.executable, "-m", "torch.distributed.run",
                "--nproc_per_node=2", "--master_port", str(PORT[0])] + base
    return [sys.executable] + base


def run_logged(cmd, log_path, timeout, stream=False):
    print(" ".join(cmd), flush=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as lf:
        if stream:
            p = subprocess.Popen(cmd, cwd=ROOT, env=ENV,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            try:
                for line in p.stdout:
                    print(line, end="", flush=True)
                    lf.write(line)
                return p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill(); lf.write("\nTIMEOUT\n"); return -9
        try:
            r = subprocess.run(cmd, cwd=ROOT, env=ENV, timeout=timeout,
                               stdout=lf, stderr=subprocess.STDOUT)
            return r.returncode
        except subprocess.TimeoutExpired:
            lf.write("\nTIMEOUT\n"); return -9


def classify(log_path):
    try:
        txt = open(log_path, errors="ignore").read()
    except Exception:
        return "no_log", ""
    tail = "\n".join(txt.strip().splitlines()[-15:])
    if "OutOfMemoryError" in txt or "CUDA out of memory" in txt:
        return "OOM", tail
    if any(k in txt for k in ("NCCL", "init_process_group",
                              "DistBackendError", "TCPStore",
                              "rendezvous", "Connection refused")):
        return "DDP_STARTUP", tail
    if "TIMEOUT" in txt:
        return "TIMEOUT", tail
    return "OTHER", tail


def probe_one(sampler, mode, ck, eff):
    ddp = mode == "ddp"
    per_rank = eff // 2 if ddp else eff
    name = f"phase3ddpprobe-{mode}-ck{ck}-eff{eff}"
    out = os.path.join(ROOT, "runs", name)
    pj = os.path.join(out, "probe.json")
    t0 = sampler.mark()
    if os.path.exists(pj):
        print(f"PROBE SKIP done {name}", flush=True)
        probe, rc, kind = json.load(open(pj)), 0, "cached"
    else:
        cmd = train_cmd(out, ["--gate-mode", "unified", "--probe-only"],
                        PROBE_STEPS, per_rank, ck, 100, ddp)
        rc = run_logged(cmd, os.path.join(out, "probe.log"), timeout=900)
        probe = json.load(open(pj)) if rc == 0 and os.path.exists(pj) else None
        kind, tail = classify(os.path.join(out, "probe.log"))
        if probe is None:
            print(f"PROBE FAIL {name} rc={rc} kind={kind}\n{tail}", flush=True)
    util = sampler.summary(t0, sampler.mark())
    if probe is None:
        return {"mode": mode, "ck": ck, "batch": eff, "per_rank": per_rank,
                "ok": False, "rc": rc, "fail_kind": kind, "util": util}
    smi_peak = max([v["mem_mb_max"] for k, v in util.items()
                    if k.startswith("gpu") and v["mem_mb_max"]] or [0])
    peak = max(probe["peak_gpu_mem_mb"] or 0, smi_peak)
    sps = probe.get("samples_per_sec_steady", probe["samples_per_sec"])
    ok = bool(peak <= PEAK_LIMIT_MB
              and probe["loss_nonfinite_steps"] == 0
              and probe["grad_nonfinite_unmanaged_steps"] == 0)
    print(f"PROBE {name} peak_mb={peak:.0f} alloc_mb="
          f"{(probe['peak_gpu_mem_mb'] or 0):.0f} smi_peak={smi_peak:.0f} "
          f"ms/step_steady={probe.get('ms_per_step_median_steady', 0):.0f} "
          f"samples/s_steady={sps:.1f} ok={ok} util={util}", flush=True)
    return {"mode": mode, "ck": ck, "batch": eff, "per_rank": per_rank,
            "ok": ok, "peak_gpu_mem_mb": peak,
            "alloc_peak_mb": probe["peak_gpu_mem_mb"],
            "smi_peak_mb": smi_peak,
            "ms_per_step_median_steady": probe.get("ms_per_step_median_steady"),
            "samples_per_sec_steady": sps,
            "loss_nf": probe["loss_nonfinite_steps"],
            "unmanaged": probe["grad_nonfinite_unmanaged_steps"],
            "skipped": probe["skipped_steps"], "util": util}


def run_probe(sampler):
    table = []
    for ck in ("none", "frozen", "all"):
        for eff in (128, 256, 512):
            table.append(probe_one(sampler, "ddp", ck, eff))
    ok = [r for r in table if r["ok"]]
    ddp_ok = bool(ok)
    if not ok:
        kinds = sorted({r.get("fail_kind", "?") for r in table})
        print(f"DDP PROBE NONE OK kinds={kinds}; FALLBACK single "
              f"ck=all batch256/512", flush=True)
        for eff in (256, 512):
            table.append(probe_one(sampler, "single", "all", eff))
        ok = [r for r in table if r["ok"]]
    assert ok, f"PROBE ALL FAIL (ddp+fallback): {table}"
    best = max(ok, key=lambda r: r["samples_per_sec_steady"])
    best["ddp_ok"] = ddp_ok
    print(f"PROBE_TABLE {json.dumps(table)}", flush=True)
    print(f"SELECTED mode={best['mode']} ck={best['ck']} "
          f"eff_batch={best['batch']} per_rank={best['per_rank']} "
          f"samples/s={best['samples_per_sec_steady']:.1f} "
          f"peak_mb={best['peak_gpu_mem_mb']:.0f} ddp_ok={ddp_ok}",
          flush=True)
    return best, table


def run_smoke(sampler, best):
    mode, ck, eff = best["mode"], best["ck"], best["batch"]
    per_rank = best["per_rank"]
    suffix = f"{mode}-ck{ck}-eff{eff}-ddpprobe"
    runs = [(f"phase3smoke-unified-r8-s0-{suffix}", ["--gate-mode", "unified"]),
            (f"phase3smoke-split-r8-s0-{suffix}", ["--gate-mode", "split"]),
            (f"phase3smoke-unified-shufflelang-r8-s0-{suffix}",
             ["--gate-mode", "unified", "--shuffle-lang"])]
    results, utils = {}, {}
    for name, extra in runs:
        out = os.path.join(ROOT, "runs", name)
        t0 = sampler.mark()
        if os.path.exists(os.path.join(out, "done.json")):
            print(f"SKIP done {name}", flush=True)
        else:
            cmd = train_cmd(out, extra, SMOKE_STEPS, per_rank, ck, 100,
                            mode == "ddp")
            rc = run_logged(cmd, os.path.join(out, "smoke.log"),
                            timeout=3600, stream=True)
            assert rc == 0, f"smoke {name} rc={rc}"
        utils[name] = sampler.summary(t0, sampler.mark())
        r = json.load(open(os.path.join(out, "result.json")))
        results[name] = r
        fv = r["final_val"]
        print(f"=== {name} ===")
        print(f"std_v {r['std_v_target']:.4f} floor {r['zero_velocity_floor']:.4f}")
        print(f"best_val {r['best_val_loss']:.4f}@{r['best_val_step']} "
              f"final_val {r['final_val_loss']:.4f} (velocity MSE) "
              f"eval_shuffle {r['eval_shuffle_lang_val_loss']:.4f}")
        print(f"grad_peak {r['grad_norm_peak_preclip']:.3f} clip {r['clip_steps']} "
              f"loss_nf {r['loss_nonfinite_steps']} managed "
              f"{r['grad_nonfinite_managed_steps']} unmanaged "
              f"{r['grad_nonfinite_unmanaged_steps']} skipped {r['skipped_steps']} "
              f"params_finite {r['params_finite']} scaler "
              f"{r['scaler_init_scale']}->{r['scaler_scale_final']} "
              f"group_nf {r['grad_nonfinite_by_group']} frozen {r.get('frozen_assert')}")
        print("step0 rel_updates", [round(x, 4) for x in r["step0"]["rel_updates"]])
        print(f"g_context {fv['g_context']:.4f} g_action {fv['g_action']:.4f} "
              f"ms/step {r['ms_per_step_median']:.0f} peak_mb "
              f"{r['peak_gpu_mem_mb']:.0f} eff_batch {r['effective_batch']} "
              f"world {r['world_size']} util {utils[name]}", flush=True)
    u, sh = results[runs[0][0]], results[runs[2][0]]
    checks = {
        "finite": all(finite_check(r) for r in results.values()),
        "rel_update_few_percent": all(
            0.01 <= sum(r["step0"]["rel_updates"]) / 8 <= 0.30
            for r in results.values()),
        "language_used": (u["eval_shuffle_lang_val_loss"] - u["final_val_loss"] > 0.02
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
                        os.path.join(ROOT, "pipeline/extract_languages.py"),
                        "--cache", cache], check=True, cwd=ROOT)
    sampler = SmiSampler(); sampler.start()
    try:
        best, table = run_probe(sampler)
        runs, results, utils, checks = run_smoke(sampler, best)
    finally:
        sampler.stop()
    ms = best["ms_per_step_median_steady"]
    est_h = 6 * 2000 * ms / 1000 / 3600  # measured mode, no assumption
    print(f"MATRIX_ESTIMATE mode={best['mode']} eff_batch={best['batch']} "
          f"ms/step={ms:.0f} 6x2000_h={est_h:.2f}"
          + (" REDUCE_TO_1500" if est_h > 7 else ""), flush=True)
    print("SMOKE_CHECKS", json.dumps(checks), flush=True)
    print("SMOKE_GATE", "PASS" if all(checks.values()) else "FAIL",
          f"wall {time.time()-t0:.0f}s", flush=True)
    summary = {"checks": checks, "selected": best, "probe_table": table,
               "matrix_estimate_h": est_h, "util": utils,
               "runs": {k: {kk: r[kk] for kk in
                            ("best_val_loss", "final_val_loss",
                             "eval_shuffle_lang_val_loss",
                             "zero_velocity_floor", "std_v_target",
                             "grad_norm_peak_preclip", "loss_nonfinite_steps",
                             "grad_nonfinite_managed_steps",
                             "grad_nonfinite_unmanaged_steps", "skipped_steps",
                             "params_finite", "ms_per_step_median",
                             "peak_gpu_mem_mb", "effective_batch",
                             "world_size")}
                        for k, r in results.items()}}
    for fn in ("phase3_probe_smoke_summary.json",
               "phase3_ddp_probe_smoke_summary.json"):
        with open(os.path.join(ROOT, "runs", fn), "w") as f:
            json.dump(summary, f, indent=1)
    if not all(checks.values()):
        raise SystemExit("SMOKE_GATE FAIL: matrix must NOT run")


if __name__ == "__main__":
    main()
