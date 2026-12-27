"""Phase3 FORMAL MATRIX, fixed config (evan 2026-12-27). No probe.

No more micro-probe / separate smoke. One script, real config:
  DDP 2 cards, micro_batch 64 x2 = global 128, accum 1, ck=all
  (do not gamble ck=off/frozen), eval_max_val=2048 every 500 steps,
  collect_stats only on log/eval steps (training forward always
  collect_stats=False in train_phase3.py), finitefix init_scale=64
  + unscale-then-norm + scheduler held on skipped steps,
  done.json resumable per run.
Order (interleaved so a mid-matrix stop still yields paired seeds):
  split s0 -> unified s0 -> split s1 -> unified s1
  -> split s2 -> unified s2, 2000 steps each, R8.
Inline gate: first run (split s0) at step 200 checks
  loss_nf=0, unmanaged=0, params_finite, skipped<=2
inside train_phase3.py. Pass: same run continues, matrix runs to
completion. Fail: train aborts exit 3 with scene dump; this script
prints log tail + gate200.json + util and aborts the matrix.
Hard wall cap 7h for the whole matrix (subprocess timeout = time
remaining). Any run failure aborts; no silent continue.
shuffle-lang 200 steps runs LAST, only if time remains (old smoke
already verified language use: shuffle 1.7047 vs split 1.3523).
Util: nvidia-smi 1s both GPUs per run, steady mean/p90 (drop first
15%), mem peak whole run. Per-run summary prints std_v/floor/
best/final/grad_peak/managed/unmanaged/skipped/g/rel_updates/
samples/s/ms-per-step/peak-per-card.
"""
import argparse, json, os, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "NCCL_DEBUG": "WARN"}
ORDER = [("split", 0), ("unified", 0), ("split", 1),
         ("unified", 1), ("split", 2), ("unified", 2)]
TAG = "ckall-b128-ddp"
PORT = [29731]


class SmiSampler:
    def __init__(self):
        self.samples, self.proc = [], None

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi",
                 "--query-gpu=index,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", "-l", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True)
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

    def summary(self, t0, t1):
        rows = [s for s in self.samples if t0 <= s[0] <= t1]
        if not rows:
            return {"n": 0, "note": "no nvidia-smi samples"}
        cut = t0 + 0.15 * (t1 - t0)  # drop load/warmup
        steady = [s for s in rows if s[0] >= cut] or rows
        out = {}
        for idx in sorted({s[1] for s in rows}):
            utils = sorted(s[2] for s in steady if s[1] == idx)
            mems = [s[3] for s in rows if s[1] == idx]
            out[f"gpu{idx}"] = {
                "util_mean": round(sum(utils) / len(utils), 1)
                if utils else None,
                "util_p90": utils[min(len(utils) - 1,
                                      int(0.9 * len(utils)))]
                if utils else None,
                "mem_mb_max": max(mems) if mems else None,
                "n": len(utils)}
        out["n"] = len(rows)
        out["note"] = "util steady=last85%; mem peak=whole run"
        return out

    def stop(self):
        if self.proc:
            self.proc.terminate()


def train_cmd(mode, seed, steps, out, gate_step=0, shuffle=False,
              val_every=500):
    base = [os.path.join(ROOT, "train_phase3.py"),
            "--gate-mode", mode, "--rounds", "8",
            "--steps", str(steps),
            "--batch", "64", "--accum", "1",  # micro64 x2 = global128
            "--grad-checkpoint-mode", "all",
            "--seed", str(seed), "--warmup", "100",
            "--val-every", str(val_every),
            "--eval-max-val", "2048", "--eval-batch", "128",
            "--scaler-init-scale", "64",
            "--gate-check-step", str(gate_step),
            "--out", out]
    if shuffle:
        base.append("--shuffle-lang")
    PORT[0] += 1
    return [sys.executable, "-m", "torch.distributed.run",
            "--nproc_per_node=2", "--master_port", str(PORT[0])] + base


def run_with_timeout(cmd, log_path, timeout):
    """Stream output; kill at timeout (7h cap). Timer thread because
    iterating stdout blocks."""
    print(" ".join(cmd), flush=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    timed_out = []
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, cwd=ROOT, env=ENV,
                             stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)

        def _kill():
            timed_out.append(True)
            p.kill()
        timer = threading.Timer(timeout, _kill)
        timer.start()
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
                lf.write(line); lf.flush()
            rc = p.wait()
        finally:
            timer.cancel()
    return (-9 if timed_out else rc)


def summarize(name, mode, seed, r, util, wall_s):
    ms = r.get("ms_per_step_median")
    s = {
        "run": name, "mode": mode, "seed": seed,
        "std_v": r.get("std_v_target"),
        "floor": r.get("zero_velocity_floor"),
        "best_val": r.get("best_val_loss"),
        "best_step": r.get("best_val_step"),
        "final_val": r.get("final_val_loss"),
        "eval_shuffle_val": r.get("eval_shuffle_lang_val_loss"),
        "grad_peak": r.get("grad_norm_peak_preclip"),
        "loss_nf": r.get("loss_nonfinite_steps"),
        "managed": r.get("grad_nonfinite_managed_steps"),
        "unmanaged": r.get("grad_nonfinite_unmanaged_steps"),
        "skipped": r.get("skipped_steps"),
        "params_finite": r.get("params_finite"),
        "g_context": r.get("final_val", {}).get("g_context"),
        "g_action": r.get("final_val", {}).get("g_action"),
        "rel_updates_final": r.get("final_val", {}).get("rel_updates"),
        "rel_updates_step0": r.get("step0", {}).get("rel_updates"),
        "gate_check": r.get("gate_check"),
        "ms_per_step_median": ms,
        "samples_per_sec_steady": (128 / (ms / 1000.0)) if ms else None,
        "samples_per_sec_wall": (r.get("samples_seen", 0) / wall_s)
        if wall_s else None,
        "peak_gpu_mem_mb_per_card_max": r.get("peak_gpu_mem_mb"),
        "util": util, "wall_s": round(wall_s, 1)}
    print("RUN_SUMMARY", json.dumps(s), flush=True)
    return s


def abort_scene(name, rc, log_path, util, elapsed_h):
    print(f"MATRIX_ABORT run={name} rc={rc} "
          f"elapsed_h={elapsed_h:.2f}", flush=True)
    print("UTIL", json.dumps(util), flush=True)
    gate = os.path.join(ROOT, "runs", name, "gate200.json")
    if os.path.exists(gate):
        print("GATE200_JSON", open(gate).read(), flush=True)
    if os.path.exists(log_path):
        tail = open(log_path).readlines()[-40:]
        print("LOG_TAIL_BEGIN", flush=True)
        print("".join(tail), flush=True)
        print("LOG_TAIL_END", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--gate-step", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=7.0)
    ap.add_argument("--shuffle-after", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="shuffle-lang 200 steps after matrix if "
                         "time remains (default on)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print fixed config/order/commands, run nothing")
    args = ap.parse_args()
    if args.steps != 2000 or args.gate_step != 200:
        print(f"WARNING nonstandard steps={args.steps} "
              f"gate_step={args.gate_step} (formal: 2000/200)",
              flush=True)
    plan = []
    for i, (mode, seed) in enumerate(ORDER):
        name = f"phase3-{mode}-r8-s{seed}-{TAG}"
        out = os.path.join(ROOT, "runs", name)
        gate = args.gate_step if i == 0 else 0
        plan.append((name, mode, seed, out,
                     train_cmd(mode, seed, args.steps, out,
                               gate_step=gate)))
    print("PHASE3_MATRIX_PLAN config=DDP micro64x2=global128 ck=all "
          "eval_max_val=2048 val_every=500 scaler_init=64 "
          f"steps={args.steps} gate_step_first_run={args.gate_step} "
          f"max_hours={args.max_hours} shuffle_after={args.shuffle_after}",
          flush=True)
    for name, mode, seed, out, cmd in plan:
        done = os.path.exists(os.path.join(out, "done.json"))
        print(f"PLAN {name} done={done} cmd={' '.join(cmd)}", flush=True)
    if args.dry_run:
        print("DRY_RUN nothing executed", flush=True)
        return
    try:
        import torch
        ndev = torch.cuda.device_count()
    except Exception:
        ndev = 0
    assert ndev >= 2, (f"DDP fixed config needs 2 CUDA devices, "
                       f"found {ndev}; not silently falling back")
    sampler = SmiSampler(); sampler.start()
    t_start = time.time()
    cap_s = args.max_hours * 3600
    summaries = {}
    try:
        for i, (name, mode, seed, out, cmd) in enumerate(plan):
            log_path = os.path.join(
                ROOT, "runs", "phase3-matrix-logs", name + ".log")
            if os.path.exists(os.path.join(out, "done.json")):
                print(f"SKIP done {name}", flush=True)
                r = json.load(open(os.path.join(out, "result.json")))
                summaries[name] = summarize(
                    name, mode, seed, r, {"note": "resumed, no util"},
                    r.get("seconds") or 0)
                continue
            elapsed = time.time() - t_start
            if elapsed >= cap_s:
                abort_scene(name, -9, log_path,
                            sampler.summary(t_start, time.time()),
                            elapsed / 3600)
                print("MATRIX_ABORT 7h cap reached before run",
                      flush=True)
                sys.exit(9)
            print(f"RUN_START {name} elapsed_h={elapsed/3600:.2f} "
                  f"remaining_h={(cap_s-elapsed)/3600:.2f}", flush=True)
            t0 = time.time()
            rc = run_with_timeout(cmd, log_path, cap_s - elapsed)
            wall = time.time() - t0
            util = sampler.summary(t0, time.time())
            if rc != 0:
                abort_scene(name, rc, log_path, util,
                            (time.time() - t_start) / 3600)
                sys.exit(rc if rc > 0 else 9)
            r = json.load(open(os.path.join(out, "result.json")))
            summaries[name] = summarize(name, mode, seed, r, util, wall)
            # projection after each run: warn early, cap still hard
            done_n = len(summaries)
            proj_h = (time.time() - t_start) / 3600 / done_n * 6
            print(f"MATRIX_PROGRESS {done_n}/6 elapsed_h="
                  f"{(time.time()-t_start)/3600:.2f} "
                  f"projected_6run_h={proj_h:.2f}", flush=True)
        # aggregate paired comparison
        import numpy as np
        for mode in ("split", "unified"):
            rs = [summaries[f"phase3-{mode}-r8-s{s}-{TAG}"]
                  for s in (0, 1, 2)]
            best = [x["best_val"] for x in rs]
            final = [x["final_val"] for x in rs]
            print(f"AGGREGATE {mode} best {np.mean(best):.4f}"
                  f"+-{np.std(best):.4f} final {np.mean(final):.4f}"
                  f"+-{np.std(final):.4f} floor {rs[0]['floor']:.4f} "
                  f"std_v {rs[0]['std_v']:.4f} "
                  f"g_context {[round(x['g_context'], 4) for x in rs]} "
                  f"g_action {[round(x['g_action'], 4) for x in rs]}",
                  flush=True)
        print("PHASE3_MATRIX_DONE 6 runs "
              f"elapsed_h={(time.time()-t_start)/3600:.2f}", flush=True)
        # shuffle last, only if time remains
        if args.shuffle_after:
            name = f"phase3-unified-shuffle-r8-s0-{TAG}"
            out = os.path.join(ROOT, "runs", name)
            last_ms = summaries[plan[-1][0]]["ms_per_step_median"] or 3000
            est_s = 200 * last_ms / 1000 * 1.5 + 300
            remaining = cap_s - (time.time() - t_start)
            if os.path.exists(os.path.join(out, "done.json")):
                print(f"SKIP done {name}", flush=True)
                r = json.load(open(os.path.join(out, "result.json")))
                summarize(name, "unified-shuffle", 0, r,
                          {"note": "resumed, no util"},
                          r.get("seconds") or 0)
            elif remaining > est_s:
                cmd = train_cmd("unified", 0, 200, out, shuffle=True,
                                val_every=100)
                log_path = os.path.join(
                    ROOT, "runs", "phase3-matrix-logs", name + ".log")
                print(f"SHUFFLE_LAST est_s={est_s:.0f} "
                      f"remaining_s={remaining:.0f}", flush=True)
                t0 = time.time()
                rc = run_with_timeout(cmd, log_path, remaining)
                util = sampler.summary(t0, time.time())
                if rc != 0:
                    abort_scene(name, rc, log_path, util,
                                (time.time() - t_start) / 3600)
                    sys.exit(rc if rc > 0 else 9)
                r = json.load(open(os.path.join(out, "result.json")))
                summarize(name, "unified-shuffle", 0, r, util,
                          time.time() - t0)
                print("SHUFFLE_DONE", flush=True)
            else:
                print(f"SHUFFLE_SKIPPED remaining_s={remaining:.0f} "
                      f"est_s={est_s:.0f}", flush=True)
    finally:
        sampler.stop()


if __name__ == "__main__":
    main()
