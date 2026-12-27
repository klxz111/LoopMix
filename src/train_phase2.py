"""Phase 2 cell runner: BridgeData V2 frozen Qwen latents + loop +
Rectified Flow action-chunk slot. One config x rounds x seed per run.

Tokens: [obs_latent+state_proj, lang_latent, action_slot] (think=0,1).
Action: chunk 8x7=56 flattened, standardized per-dim by TRAIN stats.
Metric definitions FIXED (Phase 1 lesson): best/final val_loss =
velocity MSE, zero-velocity floor mean(v*^2)~2.0 (measured on val and
reported), anytime_action_mse = one-step extrapolation, NOT sampled.
Every result.json carries config_hash + code_hash + git_hash (null if
no repo) -- cross-version batch mixing must be detectable at a glance.
Dynamics lambda locked 0. Episode-level split from cache manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as TF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.loop_block import LoopBlock, UPDATES, NORMS
from model.rectified_flow import RectifiedFlowSlot
import measure
from train_phase0 import probe_r2_split, dynamics_class

ROOT = os.path.dirname(os.path.abspath(__file__))
METRIC_DEFS = {
 "best_val_loss/final_val_loss": "Rectified Flow velocity MSE, standardized action-chunk (8x7) space: MSE(v_pred, v*=a-eps); NOT action MSE. Zero-velocity floor mean(v*^2)~2.0, measured value in result.zero_velocity_floor.",
 "anytime_action_mse[r]": "MSE(x_t+(1-t)*v_pred_r, a) standardized chunk space, one-step extrapolation round r.",
 "anytime_velocity_mse[r]": "MSE(v_pred_r, v*) per round.",
 "gate_curve": "g(r) per round r=1..R. Gate parameterization: ONE learnable scalar logit, g=sigmoid(gate_logit), shared across rounds/tokens/batch, input-independent. So g(r) is constant in r by construction; effective per-round step = g*step_scale. Any braking is global learned damping x 1/R, NOT per-round closing.",
 "probe_r2": "Ridge lambda=10 on obs-token residual per round incl round0, fit first half val/R2 second half; state=standardized proprio, action=standardized chunk first step.",
}


def hashes(cfg: dict) -> dict:
    canon = json.dumps(cfg, sort_keys=True).encode()
    code = hashlib.sha256()
    for rel in ["train_phase2.py", "model/loop_block.py",
                "model/rectified_flow.py", "measure.py"]:
        with open(os.path.join(ROOT, rel), "rb") as f:
            code.update(f.read())
    try:
        git = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=5).decode().strip()
    except Exception:
        git = None
    return {"config_hash": hashlib.sha256(canon).hexdigest()[:16],
            "code_hash": code.hexdigest()[:16], "git_hash": git}


def load_cache(cache_dir):
    lat = np.load(os.path.join(cache_dir, "bridge_latents_fp16.npy"), mmap_mode="r")
    lang = np.load(os.path.join(cache_dir, "bridge_lang_fp16.npy"))
    w = np.load(os.path.join(cache_dir, "bridge_windows.npz"))
    with open(os.path.join(cache_dir, "bridge_manifest.json")) as f:
        manifest = json.load(f)
    return lat, lang, w, manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", default="add", choices=UPDATES)
    ap.add_argument("--norm", default="pre", choices=NORMS)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--dyn-weight", type=float, default=0.0)
    ap.add_argument("--step-mode", default="none", choices=["none", "euler", "fixed"],
                    help="none: h+=F(h) (original); euler: h+=(1/R)F(h), "
                         "gated: h+=g*(1/R)F(h); fixed: add only, h+=eta*F(h), "
                         "eta is TOTAL per-round step, NOT divided by R "
                         "(eta=0.015@R8 ~ g/R with g~0.12; eta=0.009@R16).")
    ap.add_argument("--eta", type=float, default=None,
                    help="fixed-mode constant step eta (required iff fixed)")
    ap.add_argument("--cache", default=os.path.join(ROOT, "data/cache/bridge"))
    ap.add_argument("--out", default="runs/phase2-add-pre-r4-s0")
    cfg = ap.parse_args()
    assert cfg.dyn_weight == 0.0, "Phase 2 lambda locked 0"
    assert cfg.update in ("add", "gated") or cfg.step_mode == "none", \
        "step-mode euler/fixed only defined for add/gated"
    if cfg.step_mode == "fixed":
        assert cfg.update == "add", "fixed eta: add only, NO learnable gate"
        assert cfg.eta is not None and 0 < cfg.eta < 1, "fixed needs --eta in (0,1)"
    step_scale = (1.0 / cfg.rounds if cfg.step_mode == "euler"
                  else cfg.eta if cfg.step_mode == "fixed" else 1.0)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    dim, act_dim = 1024, 56

    lat, lang, w, manifest = load_cache(cfg.cache)
    val_eps = set(manifest["split"]["val_episode_rows"])
    ep_row = w["episode_row"]
    is_val = np.array([e in val_eps for e in ep_row])
    idx_tr, idx_va = np.where(~is_val)[0], np.where(is_val)[0]
    assert len(idx_tr) and len(idx_va), "empty split"
    # train-only standardization
    obs_tr = np.asarray(lat[w["frame_row"][idx_tr]], dtype=np.float32)
    obs_mean, obs_std = obs_tr.mean(0), obs_tr.std(0) + 1e-6
    lang_f = lang.astype(np.float32)
    tr_eps = sorted(set(ep_row[idx_tr].tolist()))
    lang_mean, lang_std = lang_f[tr_eps].mean(0), lang_f[tr_eps].std(0) + 1e-6
    act = w["action_chunk"].reshape(len(ep_row), -1).astype(np.float32)
    act_mean, act_std = act[idx_tr].mean(0), act[idx_tr].std(0) + 1e-6
    st = w["state"].astype(np.float32)
    st_mean, st_std = st[idx_tr].mean(0), st[idx_tr].std(0) + 1e-6
    print(f"windows tr {len(idx_tr)} va {len(idx_va)} episodes "
          f"{manifest['episodes']} device {device}", flush=True)

    def batch_tensors(sel):
        o = torch.tensor((np.asarray(lat[w["frame_row"][sel]], np.float32)
                          - obs_mean) / obs_std, device=device)
        lg = torch.tensor((lang_f[ep_row[sel]] - lang_mean) / lang_std,
                          device=device)
        s = torch.tensor((st[sel] - st_mean) / st_std, device=device)
        a = torch.tensor((act[sel] - act_mean) / act_std, device=device)
        return o, lg, s, a

    block = LoopBlock(dim, cfg.update, cfg.norm, n_heads=8).to(device)
    slot = RectifiedFlowSlot(dim, act_dim).to(device)
    state_proj = torch.nn.Linear(7, dim).to(device)
    params = list(block.parameters()) + list(slot.parameters()) + \
        list(state_proj.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    os.makedirs(cfg.out, exist_ok=True)

    def forward(o, lg, s, a, eps=None, t=None):
        x_t, v_star, t = RectifiedFlowSlot.make_target(a, t=t, eps=eps)
        h = torch.stack([o + state_proj(s), lg, slot.slot_token(x_t, t)], dim=1)
        mask = torch.zeros(h.shape[0], 3, dtype=torch.bool, device=device)
        mask[:, -1] = True
        out, trace = block(h, cfg.rounds, mask, return_trace=True,
                           step_scale=step_scale)
        return out, trace, x_t, v_star, t

    @torch.no_grad()
    def evaluate(probes=True, max_val=8192):
        block.eval(); slot.eval()
        sel = idx_va[:max_val]
        losses, av, aa = [], [], []
        trace0 = None
        for i in range(0, len(sel), 512):
            o, lg, s, a = batch_tensors(sel[i:i + 512])
            g = torch.Generator(device=device).manual_seed(999 + i)
            eps = torch.randn(a.shape, generator=g, device=device)
            t = torch.rand(a.shape[0], 1, generator=g, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out, trace, x_t, v_star, t = forward(o, lg, s, a, eps=eps, t=t)
                losses.append(float(slot.loss(out[:, -1].float(), v_star)) * len(sel[i:i+512]))
                if i == 0:
                    trace0, a0, s0, vs0 = trace, a, s, v_star
                    av = [float(TF.mse_loss(slot.velocity(tr[:, -1].float()), v_star)) for tr in trace[1:]]
                    aa = [float(TF.mse_loss(x_t + (1 - t) * slot.velocity(tr[:, -1].float()), a)) for tr in trace[1:]]
        probe_out = {}
        if probes:
            for name, y in [("state", s0), ("action", a0[:, :7])]:
                probe_out[name] = [probe_r2_split(tr[:, 0], y) for tr in trace0]
        block.train(); slot.train()
        return {"val_loss": sum(losses) / len(sel),
                "zero_velocity_floor": float((vs0 ** 2).mean()),
                "std_v_target": float(vs0.std()),
                "floor_note": "floor/std from first 512 val windows, eps seed 999",
                "anytime_velocity_mse": av, "anytime_action_mse": aa,
                "probe_r2": probe_out,
                "residual_norms": measure.residual_norms(trace0),
                "adjacent_cosine": measure.adjacent_cosine(trace0),
                "norm_ratios": measure.norm_ratios(trace0),
                "gate_value": float(torch.sigmoid(block.gate_logit.detach())),
                "gate_logit": float(block.gate_logit.detach()),
                "gate_curve": [float(torch.sigmoid(block.gate_logit.detach()))]*cfg.rounds,
                "gate_curve_std": [0.0]*cfg.rounds,
                "effective_step": float(torch.sigmoid(block.gate_logit.detach()))*step_scale if cfg.update=="gated" else step_scale}

    order = rng.permutation(idx_tr); ptr = 0
    losses, val_hist, step_times = [], [], []
    # step-ablation instrumentation (measurement only, no dynamics change):
    grad_peak, grad_peak_step = 0.0, -1
    loss_nonfinite = grad_nonfinite = trace_nonfinite = 0
    trace_max_abs_peak, scaler_scale_min = 0.0, float("inf")
    overflow_steps = 0  # GradScaler halved scale => inf/nan grads found
    t0 = time.time()
    with open(os.path.join(cfg.out, "train.jsonl"), "w") as log:
        for step in range(cfg.steps):
            ts = time.time()
            if ptr + cfg.batch > len(order):
                order = rng.permutation(idx_tr); ptr = 0
            sel = order[ptr:ptr + cfg.batch]; ptr += cfg.batch
            o, lg, s, a = batch_tensors(sel)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out, trace, x_t, v_star, t = forward(o, lg, s, a)
                loss = slot.loss(out[:, -1].float(), v_star)
            opt.zero_grad()
            scaler.scale(loss).backward()
            # unscale before measuring so grad_norm is in true units
            # (Phase 2 matrix logged scaler-scaled grads; ablation arms
            # share this logging, updates themselves unchanged).
            scaler.unscale_(opt)
            gn = measure.grad_norm(block)
            scale_before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            if scaler.get_scale() < scale_before:
                overflow_steps += 1
            scaler_scale_min = min(scaler_scale_min, scaler.get_scale())
            if not np.isfinite(float(loss.detach())):
                loss_nonfinite += 1
            if np.isfinite(gn):
                if gn > grad_peak:
                    grad_peak, grad_peak_step = gn, step
            else:
                grad_nonfinite += 1
            tmax = max(float(tr.float().abs().max()) for tr in trace)
            if np.isfinite(tmax):
                trace_max_abs_peak = max(trace_max_abs_peak, tmax)
            else:
                trace_nonfinite += 1
            if device == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.time() - ts)
            losses.append(float(loss))
            rec = {"step": step, "train_loss": float(loss),
                   "grad_norm_block": gn, "trace_max_abs": tmax,
                   "scaler_scale": scaler.get_scale(),
                   "residual_norms": measure.residual_norms(trace),
                   "adjacent_cosine": measure.adjacent_cosine(trace)}
            if step % cfg.val_every == 0 or step == cfg.steps - 1:
                ev = evaluate(probes=False)
                rec["val_loss"] = ev["val_loss"]
                val_hist.append({"step": step, "val_loss": ev["val_loss"],
                                 "train_loss": float(loss)})
                print(f"step {step} train {float(loss):.4f} "
                      f"val {ev['val_loss']:.4f}", flush=True)
            log.write(json.dumps(rec) + "\n")
    final = evaluate()
    best = min(val_hist, key=lambda r: r["val_loss"])
    cfgd = vars(cfg)
    result = {"metric_definitions": METRIC_DEFS, **hashes(cfgd),
              "config": cfgd, "best_val_loss": best["val_loss"],
              "best_val_step": best["step"],
              "final_val_loss": final["val_loss"],
              "zero_velocity_floor": final["zero_velocity_floor"],
              "std_v_target": final["std_v_target"],
              "step_mode": cfg.step_mode, "step_scale": step_scale, "eta": cfg.eta,
              "grad_norm_peak": grad_peak, "grad_norm_peak_step": grad_peak_step,
              "loss_nonfinite_steps": loss_nonfinite,
              "grad_nonfinite_steps": grad_nonfinite,
              "trace_nonfinite_steps": trace_nonfinite,
              "trace_max_abs_peak": trace_max_abs_peak,
              "fp16_overflow_steps": overflow_steps,
              "scaler_scale_min": (scaler_scale_min
                                   if np.isfinite(scaler_scale_min) else None),
              "dynamics_class": dynamics_class(final),
              "gate_value": final["gate_value"], "gate_logit": final["gate_logit"],
              "gate_curve": final["gate_curve"], "gate_curve_std": final["gate_curve_std"],
              "effective_step": final["effective_step"],
              "windows_train": int(len(idx_tr)), "windows_val": int(len(idx_va)),
              "episodes": manifest["episodes"],
              "train_loss_first50": float(np.mean(losses[:50])),
              "train_loss_last50": float(np.mean(losses[-50:])),
              "val_history": val_hist, "final_val": final,
              "seconds": time.time() - t0,
              "ms_per_step_median": float(np.median(step_times) * 1000),
              "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() / 1e6
                                  if device == "cuda" else None),
              "device": device, "amp_fp16": use_amp}
    with open(os.path.join(cfg.out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(cfg.out, "done.json"), "w") as f:
        json.dump({"done": True, "best_val_loss": best["val_loss"],
                   "final_val_loss": final["val_loss"],
                   "config_hash": result["config_hash"],
                   "code_hash": result["code_hash"]}, f)
    torch.save({"block": block.state_dict(), "slot": slot.state_dict(),
                "state_proj": state_proj.state_dict(), "config": cfgd},
               os.path.join(cfg.out, "checkpoint.pt"))
    print("RESULT", cfg.update, cfg.norm, "R", cfg.rounds, "seed", cfg.seed,
          "best", round(best["val_loss"], 4), "final",
          round(final["val_loss"], 4), "floor",
          round(final["zero_velocity_floor"], 3), flush=True)


if __name__ == "__main__":
    main()
