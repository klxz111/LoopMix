"""Audit one Phase1 checkpoint: print 4 numbers from SAME unmodified
checkpoint + recorded result fields + train curve tail + file mtimes.

Usage (Kaggle interactive, in loop-latent dir):
  python kaggle/audit_checkpoint.py --run runs/phase1-add-pre-r4-s0
  python kaggle/audit_checkpoint.py --all   # every phase1-* run, compact

Prints per run:
  std(v_target), zero-velocity floor mean(v_target^2),
  flow velocity MSE (recomputed, seed999 val protocol),
  anytime action MSE last round (recomputed),
  recorded best_val_loss/final_val_loss/anytime from result.json,
  train_loss first50/last50 + last 5 train.jsonl train_loss,
  result.json/checkpoint.pt mtime + sha256[:12] (overwrite detection).
Read-only: never writes result.json.
"""
from __future__ import annotations
import argparse, glob, hashlib, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as TF
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_phase0 import build_windows, load_latents
from model.loop_block import LoopBlock
from model.rectified_flow import RectifiedFlowSlot

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/phase1-add-pre-r4-s0")
ap.add_argument("--all", action="store_true")
cfg = ap.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
table, wins_tr, wins_va, _ = build_windows(16, 4)
lat, pos = load_latents()
def obs_of(wins):
    rows = np.array([pos[s] for _, s in wins])
    return torch.from_numpy(np.asarray(lat[rows], dtype=np.float32))
obs_tr, obs_va = obs_of(wins_tr), obs_of(wins_va)
obs_mean, obs_std = obs_tr.mean(0), obs_tr.std(0) + 1e-6
starts = np.array([s for _, s in wins_tr])
sm = table["observation.state"][starts].mean(0); ss = table["observation.state"][starts].std(0) + 1e-6
am = table["action"][starts + 15].mean(0); asd = table["action"][starts + 15].std(0) + 1e-6
st = np.array([w[1] for w in wins_va])
o = ((obs_va - obs_mean) / obs_std).to(device)
s = torch.tensor((table["observation.state"][st] - sm) / ss, dtype=torch.float32, device=device)
a = torch.tensor((table["action"][st + 15] - am) / asd, dtype=torch.float32, device=device)

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]

def audit(run_dir):
    rp = os.path.join(run_dir, "result.json"); ck = os.path.join(run_dir, "checkpoint.pt")
    r = json.load(open(rp))
    state = torch.load(ck, map_location=device, weights_only=False)
    block = LoopBlock(1024, r["update"], r["norm"], n_heads=8).to(device)
    slot = RectifiedFlowSlot(1024, 2).to(device)
    state_proj = torch.nn.Linear(2, 1024).to(device)
    block.load_state_dict(state["block"]); slot.load_state_dict(state["slot"])
    state_proj.load_state_dict(state["state_proj"]); block.eval(); slot.eval()
    with torch.no_grad():
        g = torch.Generator(device=device).manual_seed(999)
        eps = torch.randn(a.shape, generator=g, device=device)
        t = torch.rand(a.shape[0], 1, generator=g, device=device)
        x_t, v_star, t = slot.make_target(a, t=t, eps=eps)
        h = torch.stack([o + state_proj(s), slot.slot_token(x_t, t)], dim=1)
        mask = torch.zeros(h.shape[0], 2, dtype=torch.bool, device=device); mask[:, -1] = True
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            out, trace = block(h, r["rounds"], mask, return_trace=True)
        v_pred = slot.velocity(out[:, -1].float())
        vel_mse = float(TF.mse_loss(v_pred, v_star))
        act_mse = float(TF.mse_loss(x_t + (1 - t) * v_pred, a))
    tail = []
    jl = os.path.join(run_dir, "train.jsonl")
    if os.path.exists(jl):
        rows = [json.loads(x) for x in open(jl)]
        tail = [round(x["train_loss"], 4) for x in rows[-5:]]
    print(json.dumps({
        "run": os.path.basename(run_dir),
        "std_v_target": round(float(v_star.std()), 4),
        "zero_velocity_floor_mean_v2": round(float((v_star ** 2).mean()), 4),
        "recomputed_velocity_mse": round(vel_mse, 4),
        "recomputed_anytime_action_mse_last": round(act_mse, 4),
        "recorded_best_val_loss": r.get("best_val_loss"),
        "recorded_final_val_loss": r.get("final_val_loss"),
        "recorded_anytime_a_last": (r["final_val"]["anytime_action_mse"][-1]
                                    if r["final_val"].get("anytime_action_mse") else None),
        "recorded_anytime_v_last": (r["final_val"]["anytime_velocity_mse"][-1]
                                    if r["final_val"].get("anytime_velocity_mse") else None),
        "train_first50": r.get("train_loss_first50"),
        "train_last50": r.get("train_loss_last50"),
        "train_tail5": tail,
        "result_mtime": time.strftime("%F %T", time.localtime(os.path.getmtime(rp))),
        "ckpt_mtime": time.strftime("%F %T", time.localtime(os.path.getmtime(ck))),
        "result_sha12": sha(rp), "ckpt_sha12": sha(ck),
        "probe_backfilled": r.get("probe_backfilled", False),
    }), flush=True)

dirs = sorted(glob.glob("runs/phase1-*-r*-s*")) if cfg.all else [cfg.run]
for d in dirs:
    if os.path.exists(os.path.join(d, "result.json")):
        audit(d)
print("AUDIT_DONE read-only, nothing written")
