"""Phase 0 single-cell training: frozen Qwen latents + loop thinking +
standard Rectified Flow action slot. Also the Phase 1 cell runner
(one config x rounds x seed per invocation; no multi-config scan here).

Protocol (red lines 2026-12-26):
  * v1 matrix conclusions void; this script produces fresh numbers only.
  * Dynamics MSE regularizer lambda defaults to 0 (off).
  * dim=1024 frozen Qwen3.5 vision latents, pre-encoded fp16 .npy mmap.
    No random-projection encoder anywhere.
  * Episode-level train/val split (fixed seed 0 across run seeds).
    Conclusions from val loss, never train loss.
  * Metrics: train/val RF loss, per-round residual norms, per-round
    grad norms (d loss / d h_r), adjacent-round cosine + norm ratios,
    anytime velocity/action MSE per round, linear probe (ridge, fit/eval
    split halves) early-vs-late round R2 for state position and action.
  * Loop rounds = compute iterations of the velocity network, NOT RF
    integration steps. Sampling (Euler over t) is separate, eval-only.
  * fp16 autocast on CUDA (T4), GradScaler; step time + peak memory
    reported. done.json written on completion for resume checks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as TF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.loop_block import LoopBlock, UPDATES, NORMS
from model.rectified_flow import RectifiedFlowSlot
from pipeline.pusht import load_table, episode_bounds, make_windows
from pipeline.split import split_episodes, Episode
import measure

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "cache")


def load_latents():
    lat = np.load(os.path.join(CACHE, "pusht_qwen_latents_fp16.npy"),
                  mmap_mode="r")
    idx = np.load(os.path.join(CACHE, "pusht_qwen_latents_index.npy"))
    return lat, {int(g): i for i, g in enumerate(idx)}


def build_windows(horizon, stride, val_frac=0.11, test_frac=0.035):
    table = load_table()
    bounds = episode_bounds(table["episode_index"])
    eps = [Episode(episode_id=str(e), source="pusht", domain="robot",
                   length=bounds[e][1] - bounds[e][0], has_action=True)
           for e in sorted(bounds)]
    # Phase 1: val expanded 6 -> 25 episodes (val_frac .11, test .035,
    # seed 0 fixed across run seeds): tr/va/te = 174/25/7 episodes.
    tr, va, te = split_episodes(eps, val_frac=val_frac,
                                test_frac=test_frac, seed=0)
    wins_tr = make_windows(table, bounds, [int(e.episode_id) for e in tr],
                           horizon, stride=stride)
    wins_va = make_windows(table, bounds, [int(e.episode_id) for e in va],
                           horizon, stride=stride)
    return table, wins_tr, wins_va, (len(tr), len(va), len(te))


def probe_r2_split(feats: torch.Tensor, targets: torch.Tensor,
                   ridge: float = 10.0) -> float:
    """Ridge probe fit on first half, R2 on second half (no same-set R2)."""
    x = feats.detach().float().cpu()
    y = targets.detach().float().cpu()
    if y.dim() == 1:
        y = y.unsqueeze(1)
    n = x.shape[0] // 2
    x = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)
    A = x[:n].T @ x[:n] + ridge * torch.eye(x.shape[1])
    W = torch.linalg.solve(A, x[:n].T @ y[:n])
    pred = x[n:] @ W
    ss_res = ((y[n:] - pred) ** 2).sum()
    ss_tot = ((y[n:] - y[n:].mean(0)) ** 2).sum().clamp(min=1e-9)
    return float(1 - ss_res / ss_tot)


METRIC_DEFS = {
 "best_val_loss/final_val_loss": "Rectified Flow velocity MSE in standardized action space: MSE(v_pred, v*=a-eps), a standardized by train-split stats, eps~N(0,I), t~U[0,1] fixed seed999 on val; NOT action MSE. Zero-velocity floor mean(v*^2) ~= 2.0 (std(v*)~=sqrt2; anytime_action zero-vel floor ~= 2/3).",
 "anytime_action_mse[r]": "MSE(x_t+(1-t)*v_pred_r, a) standardized action space, one-step RF extrapolation from round r velocity; r=1..R. NOT sampled action error.",
 "anytime_velocity_mse[r]": "MSE(v_pred_r, v*) per round.",
 "probe_r2": "Ridge (lambda=10) on think-token residual per round incl input round0, fit first half val / R2 second half; position=standardized agent_pos, action=standardized action.",
}
def dynamics_class(final):
    """Phase 1 classification (lambda=0), rules fixed in advance.

    Inputs: final-val per-round residual norms (mean over tokens),
    adjacent cosine, norm ratios.
      collapse : any non-finite norm/loss, or final norm > 3x input
                 norm, or final norm < 0.1x input norm, or
                 final_val_loss > 2.0 (worse than ~zero-velocity
                 floor E||v*||^2/2 ~= 1.0 by 2x).
      attractor: last adjacent cosine > 0.99 and last norm ratio in
                 [0.95, 1.05] (converged fixed point).
      flow     : otherwise (norms bounded, state still moving).
    """
    n = final["residual_norms"]; cos = final["adjacent_cosine"]
    ratio = final["norm_ratios"]
    if (not all(np.isfinite(n)) or not np.isfinite(final["val_loss"])
            or n[-1] > 3 * max(n[0], 1e-9) or n[-1] < 0.1 * n[0]
            or final["val_loss"] > 2.0):
        return "collapse"
    if cos and cos[-1] > 0.99 and ratio and 0.95 <= ratio[-1] <= 1.05:
        return "attractor"
    return "flow"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", default="mix", choices=UPDATES)
    ap.add_argument("--norm", default="pre", choices=NORMS)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--dyn-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--val-frac", type=float, default=0.11)
    ap.add_argument("--test-frac", type=float, default=0.035)
    ap.add_argument("--amp", choices=["auto", "off"], default="auto",
                    help="auto: fp16 autocast on CUDA; off: force fp32")
    ap.add_argument("--out", default="runs/phase0-mix-pre-r4")
    cfg = ap.parse_args()
    assert cfg.dyn_weight == 0.0 or cfg.dyn_weight > 0  # explicit opt-in only
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and cfg.amp == "auto"
    dim = 1024

    table, wins_tr, wins_va, split_counts = build_windows(
        cfg.horizon, cfg.stride, cfg.val_frac, cfg.test_frac)
    lat, pos = load_latents()
    print(f"episodes tr/va/te {split_counts} windows tr {len(wins_tr)} "
          f"va {len(wins_va)} latents {lat.shape} device {device}",
          flush=True)

    def obs_of(wins):
        rows = np.array([pos[s] for _, s in wins])
        return torch.from_numpy(np.asarray(lat[rows], dtype=np.float32))

    obs_tr, obs_va = obs_of(wins_tr), obs_of(wins_va)
    # Standardization from TRAIN split only (obs latent, state, action).
    obs_mean, obs_std = obs_tr.mean(0), obs_tr.std(0) + 1e-6
    starts_tr = np.array([s for _, s in wins_tr])
    state_mean = table["observation.state"][starts_tr].mean(0)
    state_std = table["observation.state"][starts_tr].std(0) + 1e-6
    act_idx = starts_tr + cfg.horizon - 1
    act_mean = table["action"][act_idx].mean(0)
    act_std = table["action"][act_idx].std(0) + 1e-6
    print(f"obs latent std {float(obs_tr.std()):.4f} norm "
          f"{float(obs_tr.norm(dim=1).mean()):.3f} act_std {act_std}",
          flush=True)

    def batch_tensors(wins, obs, sel):
        st = np.array([wins[i][1] for i in sel])
        o = ((obs[sel] - obs_mean) / obs_std).to(device)
        s = torch.tensor((table["observation.state"][st] - state_mean)
                         / state_std, dtype=torch.float32, device=device)
        a = torch.tensor((table["action"][st + cfg.horizon - 1] - act_mean)
                         / act_std, dtype=torch.float32, device=device)
        return o, s, a

    block = LoopBlock(dim, cfg.update, cfg.norm, n_heads=8).to(device)
    slot = RectifiedFlowSlot(dim, 2).to(device)
    state_proj = torch.nn.Linear(2, dim).to(device)
    params = (list(block.parameters()) + list(slot.parameters())
              + list(state_proj.parameters()))
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    os.makedirs(cfg.out, exist_ok=True)

    def forward(o, s, a, eps=None, t=None):
        x_t, v_star, t = RectifiedFlowSlot.make_target(a, t=t, eps=eps)
        think = o + state_proj(s)
        h = torch.stack([think, slot.slot_token(x_t, t)], dim=1)  # [B,2,dim]
        mask = torch.zeros(h.shape[0], 2, dtype=torch.bool, device=device)
        mask[:, -1] = True
        out, trace = block(h, cfg.rounds, mask, return_trace=True)
        return out, trace, x_t, v_star, t

    @torch.no_grad()
    def evaluate(n_val=100000, probes=True):
        block.eval(); slot.eval()
        sel = list(range(min(n_val, len(wins_va))))
        o, s, a = batch_tensors(wins_va, obs_va, sel)
        g = torch.Generator(device=device).manual_seed(999)
        eps = torch.randn(a.shape, generator=g, device=device)
        t = torch.rand(a.shape[0], 1, generator=g, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16,
                                enabled=use_amp):
            out, trace, x_t, v_star, t = forward(o, s, a, eps=eps, t=t)
            val_loss = float(slot.loss(out[:, -1].float(), v_star))
            anytime_v = [float(TF.mse_loss(slot.velocity(tr[:, -1].float()),
                                           v_star)) for tr in trace[1:]]
            anytime_a = [float(TF.mse_loss(
                x_t + (1 - t) * slot.velocity(tr[:, -1].float()), a))
                for tr in trace[1:]]
        probe_out = {}
        if probes:  # BUGFIX: was `probes={}` shadowing param -> always falsy, R2 empty
            for name, y in [("position", s), ("action", a)]:
                probe_out[name] = [probe_r2_split(tr[:, 0], y) for tr in trace]
        block.train(); slot.train()
        return {"val_loss": val_loss, "anytime_velocity_mse": anytime_v,
                "anytime_action_mse": anytime_a, "probe_r2": probe_out,
                "residual_norms": measure.residual_norms(trace),
                "residual_norms_think": [float(tr[:, 0].norm(dim=-1).mean())
                                         for tr in trace],
                "residual_norms_slot": [float(tr[:, 1].norm(dim=-1).mean())
                                        for tr in trace],
                "adjacent_cosine": measure.adjacent_cosine(trace),
                "norm_ratios": measure.norm_ratios(trace)}

    def grad_norms_per_round(o, s, a):
        """d loss / d h_r norms on one val batch (eval-only, no step)."""
        sel = list(range(min(128, len(wins_va))))
        o, s, a = batch_tensors(wins_va, obs_va, sel)
        g = torch.Generator(device=device).manual_seed(999)
        eps = torch.randn(a.shape, generator=g, device=device)
        t = torch.rand(a.shape[0], 1, generator=g, device=device)
        x_t, v_star, t = RectifiedFlowSlot.make_target(a, t=t, eps=eps)
        h = torch.stack([o + state_proj(s), slot.slot_token(x_t, t)], dim=1)
        mask = torch.zeros(h.shape[0], 2, dtype=torch.bool, device=device)
        mask[:, -1] = True
        trace = [h]
        cur = h
        for _ in range(cfg.rounds):
            cur = block.step(cur, mask)
            if cur.requires_grad:
                cur.retain_grad()
            trace.append(cur)
        loss = slot.loss(trace[-1][:, -1], v_star)
        loss.backward()
        norms = [float(tr.grad.norm(dim=-1).mean()) if tr.grad is not None
                 else None for tr in trace[1:]]
        opt.zero_grad(set_to_none=True)
        return norms

    order = rng.permutation(len(wins_tr)); ptr = 0
    losses, val_hist, step_times = [], [], []
    t0 = time.time()
    with open(os.path.join(cfg.out, "train.jsonl"), "w") as log:
        for step in range(cfg.steps):
            ts = time.time()
            if ptr + cfg.batch > len(order):
                order = rng.permutation(len(wins_tr)); ptr = 0
            sel = order[ptr:ptr + cfg.batch].tolist(); ptr += cfg.batch
            o, s, a = batch_tensors(wins_tr, obs_tr, sel)
            with torch.amp.autocast("cuda", dtype=torch.float16,
                                    enabled=use_amp):
                out, trace, x_t, v_star, t = forward(o, s, a)
                loss = slot.loss(out[:, -1].float(), v_star)
                if cfg.dyn_weight > 0:
                    loss_dyn = sum(TF.mse_loss(trace[i + 1].float(),
                                               trace[i].float().detach())
                                   for i in range(len(trace) - 1)) \
                        / max(len(trace) - 1, 1)
                    loss = loss + cfg.dyn_weight * loss_dyn
            opt.zero_grad()
            scaler.scale(loss).backward()
            gn = measure.grad_norm(block)
            scaler.step(opt); scaler.update()
            if device == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.time() - ts)
            losses.append(float(loss))
            rec = {"step": step, "train_loss": float(loss),
                   "grad_norm_block": gn,
                   "residual_norms": measure.residual_norms(trace),
                "residual_norms_think": [float(tr[:, 0].norm(dim=-1).mean())
                                         for tr in trace],
                "residual_norms_slot": [float(tr[:, 1].norm(dim=-1).mean())
                                        for tr in trace],
                   "adjacent_cosine": measure.adjacent_cosine(trace),
                   "norm_ratios": measure.norm_ratios(trace),
                   "update": cfg.update, "norm": cfg.norm,
                   "rounds": cfg.rounds, "seed": cfg.seed,
                   "dyn_weight": cfg.dyn_weight}
            if step % cfg.val_every == 0 or step == cfg.steps - 1:
                ev = evaluate(probes=False)
                rec["val"] = ev
                val_hist.append({"step": step, "val_loss": ev["val_loss"],
                                 "train_loss": float(loss)})
                print(f"step {step} train {float(loss):.4f} "
                      f"val {ev['val_loss']:.4f} anytime_a_last "
                      f"{ev['anytime_action_mse'][-1]:.4f} norms "
                      f"{[round(n,2) for n in ev['residual_norms']]}",
                      flush=True)
            log.write(json.dumps(rec) + "\n")
    dt = time.time() - t0
    final = evaluate()
    final["grad_norms_per_round"] = grad_norms_per_round(None, None, None)
    peak_mb = (torch.cuda.max_memory_allocated() / 1e6
               if device == "cuda" else None)
    best = min(val_hist, key=lambda r: r["val_loss"]) if val_hist else None
    result = {"metric_definitions": METRIC_DEFS, "best_val_loss": best["val_loss"] if best else None,
              "best_val_step": best["step"] if best else None,
              "final_val_loss": final["val_loss"],
              "split_episodes_tr_va_te": list(split_counts),
              "dynamics_class": dynamics_class(final),
              "update": cfg.update, "norm": cfg.norm, "rounds": cfg.rounds,
              "seed": cfg.seed, "dyn_weight": cfg.dyn_weight, "dim": dim,
              "encoder": "qwen3.5-0.8b-visual-frozen-preencoded",
              "steps": cfg.steps, "batch": cfg.batch,
              "epochs": cfg.steps * cfg.batch / len(wins_tr),
              "windows_train": len(wins_tr), "windows_val": len(wins_va),
              "train_loss_first50": float(np.mean(losses[:50])),
              "train_loss_last50": float(np.mean(losses[-50:])),
              "val_history": val_hist, "final_val": final,
              "seconds": dt,
              "ms_per_step_median": float(np.median(step_times) * 1000),
              "peak_gpu_mem_mb": peak_mb, "device": device,
              "amp_fp16": use_amp}
    with open(os.path.join(cfg.out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(cfg.out, "done.json"), "w") as f:
        json.dump({"done": True, "val_loss": final["val_loss"],
                   "best_val_loss": result["best_val_loss"],
                   "best_val_step": result["best_val_step"]}, f)
    torch.save({"block": block.state_dict(), "slot": slot.state_dict(),
                "state_proj": state_proj.state_dict(),
                "config": vars(cfg)}, os.path.join(cfg.out, "checkpoint.pt"))
    print("RESULT " + json.dumps({
        k: result[k] for k in ["update", "norm", "rounds", "seed",
                               "train_loss_first50", "train_loss_last50",
                               "ms_per_step_median", "peak_gpu_mem_mb",
                               "seconds"]})
        + f" val_loss {final['val_loss']:.4f}", flush=True)


if __name__ == "__main__":
    main()
