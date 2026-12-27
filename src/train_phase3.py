"""Phase 3 (revised) cell runner: prelude -> looped core -> coda.

Tokens: [lang token sequence (real tokens, frozen embed), vis+state,
register x4 (NOT thinking: no auxiliary supervision), action slot].
No padding anywhere: batches are length-grouped by instruction token
length (linear-attention reference impl leaks pad states via conv/dt
biases even with mask -- measured pad-invariance maxdiff 0.375 -- so
padding is eliminated by construction, not masked).
Backbone: Qwen3.5-0.8B layers 0-11 prelude frozen, 12-15 looped core
FULLY trainable (~83M, no LoRA), 16-23 coda frozen, final norm frozen.
Update h += (g_role/R) F(h), F = Core(h)-h. Arms: unified g vs split
g_context/g_action; only gate parameterization differs.
grad_clip=1.0 mandatory. batch 128 default. Metric: best/final val =
RF velocity MSE; floor/std_v measured and reported every run.

Finite fix (2026-12-27, PHASE3_FINITE_FIX.md): smoke gate failed only
finite=False -- loss_nf=0, grad_nf=overflow=7/8/9 per 200 steps.
GradScaler default init_scale=65536 is far too high for this grad
regime (preclip norm peak 9-26, loss O(1)): scaled grads overflow
fp16 in the frozen fp16 prelude/coda grad path, scaler skips the
step and backoffs. Backoff arithmetic: last overflow at scale
1024/512/256, clean thereafter at 512/256/128. Fix: init_scale=64
(below every observed clean scale; underflow headroom still large,
grad_h elements ~1e-3..1e-1 -> scaled 0.064..6.4, fp16 min normal
6e-5), growth_interval huge (scale only backoffs within a run, no
growth-induced skip confound between arms), clip only when grad norm
finite (clip_grad_norm_ on inf grads writes NaN via inf*0 -- measured
locally), scheduler advances only on non-skipped steps, skipped /
managed / unmanaged nonfinite counted separately, trainable params
checked finite at end. Architecture semantics unchanged.
"""
from __future__ import annotations

import argparse, hashlib, json, os, subprocess, sys, time
from datetime import timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.phase3_core import PreludeLoopCoda, GATE_MODES, CORE_LAYERS
from model.rectified_flow import RectifiedFlowSlot
import measure
from train_phase0 import probe_r2_split, dynamics_class
from train_phase2 import load_cache

ROOT = os.path.dirname(os.path.abspath(__file__))
METRIC_DEFS = {
 "best_val_loss/final_val_loss": "RF velocity MSE, standardized action-chunk 8x7, v*=a-eps detached; NOT action MSE.",
 "zero_velocity_floor/std_v_target": "mean(v*^2) / std(v*) on first 512 val windows, eps seed 999. Bridge floor ~1.895, std_v ~1.3765 (Phase 2 measured).",
 "rel_updates": "per core round ||(g_role/R)F(h)||/||h|| mean over valid tokens; step0 and final. Target a few percent.",
 "gates": "unified: one scalar g. split: g_context (lang/vis/register) vs g_action. init g=0.5 both. g_think is a legacy alias of g_context; slots are registers, not thinking.",
 "register": "4 learnable register tokens, NO auxiliary supervision. Do not call them thinking in reports.",
 "anytime_velocity_mse": "pre-coda core-trace action token through readout_norm+readout per round (probe readout, not coda path).",
 "shuffle_lang": "language token sequences permuted within batch (train+val) for control run; eval_shuffle_val permutes val language only on the trained model.",
 "finite": "loss_nf = forward nonfinite (true fail). grad_nf_managed = nonfinite grads where scaler skipped the step, params untouched. grad_nf_unmanaged = nonfinite grads that reached optimizer (true fail). params_finite checked on all trainable params at end. Smoke gate: loss_nf==0, unmanaged==0, params_finite, skipped<=2/200.",
}


def hashes(cfg):
    code = hashlib.sha256()
    for rel in ["train_phase3.py", "model/phase3_core.py",
                "model/rectified_flow.py", "measure.py"]:
        with open(os.path.join(ROOT, rel), "rb") as f:
            code.update(f.read())
    try:
        git = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL,
                                      timeout=5).decode().strip()
    except Exception:
        git = None
    return {"config_hash": hashlib.sha256(
                json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16],
            "code_hash": code.hexdigest()[:16], "git_hash": git}


def optimizer_step(opt, sched, scaler, param_groups, grad_clip):
    """One optimizer step with finite guard. Assumes scaler.scale(loss)
    .backward() already done. Returns dict(gn, group_gns, skipped).

    Order: unscale -> measure total norm WITHOUT mutating grads ->
    clip only if finite -> scaler.step (internally skips on found_inf
    when enabled; explicit skip when scaler disabled, e.g. CPU, where
    scaler.step would step inf grads straight into params) ->
    scaler.update (backoff on overflow) -> sched.step only if the
    optimizer actually stepped.
    clip_grad_norm_ must never see inf/nan grads: clip coef = 1/inf = 0
    and inf*0 writes NaN into grads (measured, torch 2.16). The old
    code relied on scaler found_inf (captured at unscale) to skip
    anyway; correct but fragile and it destroyed the evidence.
    """
    scaler.unscale_(opt)
    group_gns = []
    for plist in param_groups:  # list of param lists, for localization
        grads = [p.grad for p in plist if p.grad is not None]
        # get_total_norm takes the tensors themselves, NOT parameters
        # (passing params silently norms the weights -- caught in test)
        gn_g = float(torch.nn.utils.get_total_norm(grads)) \
            if grads else 0.0
        group_gns.append(gn_g)
    gn = float(np.sqrt(sum(x * x for x in group_gns))) \
        if all(np.isfinite(group_gns)) else float("inf") \
        if any(np.isinf(group_gns)) else float("nan")
    if np.isfinite(gn):
        torch.nn.utils.clip_grad_norm_(
            [p for plist in param_groups for p in plist], grad_clip)
    before = scaler.get_scale()
    if np.isfinite(gn) or scaler.is_enabled():
        scaler.step(opt)  # enabled+inf: internal skip, no param write
    # else: scaler disabled (CPU) + nonfinite grads: skip explicitly
    scaler.update()
    skipped = (not np.isfinite(gn)) or (scaler.get_scale() < before)
    if not skipped:
        sched.step()
    return {"gn": gn, "group_gns": group_gns, "skipped": bool(skipped),
            "scale_before": before, "scale_after": scaler.get_scale()}


def finite_gate_pass(loss_nf, unmanaged, params_finite, skipped):
    """Inline gate at step 200 (evan 2026-12-27). skipped<=2 fixed,
    not scaled: gate is defined at exactly 200 steps."""
    return bool(loss_nf == 0 and unmanaged == 0 and params_finite
                and skipped <= 2)


def load_languages(cache_dir, manifest):
    """Full instruction texts per episode row. Sources, in order:
    bridge_languages.json (written by pipeline/extract_languages.py),
    else parts/*.npz 'languages' concatenated in sorted part order and
    capped to manifest episodes (same merge order as preencode)."""
    p = os.path.join(cache_dir, "bridge_languages.json")
    if os.path.exists(p):
        langs = json.load(open(p))
        assert len(langs) == manifest["episodes"], \
            f"languages {len(langs)} != episodes {manifest['episodes']}"
        return langs, "bridge_languages.json"
    parts = os.path.join(cache_dir, "parts")
    assert os.path.isdir(parts), \
        "no bridge_languages.json and no parts/: re-stream text-only " \
        "via pipeline/extract_languages.py --restream"
    langs = []
    for pf in sorted(f for f in os.listdir(parts) if f.endswith(".npz")):
        d = np.load(os.path.join(parts, pf), allow_pickle=False)
        langs.extend(d["languages"].tolist())
    langs = langs[:manifest["episodes"]]
    assert len(langs) == manifest["episodes"], \
        f"parts languages {len(langs)} != episodes {manifest['episodes']}"
    return langs, "parts/*.npz languages"


class SpecialTokens(nn.Module):
    """vis/register/action tokens aligned to embedding scale:
    LayerNorm(direction) * learnable scale, scale init = embed row
    norm / sqrt(dim) ~= 0.627/32 = 0.0196, so token norm ~= embed norm.
    Never std=1.0 (norm 32) naked into pretrained layers."""

    def __init__(self, dim=1024, n_register=4, act_dim=56,
                 embed_norm=0.627):
        super().__init__()
        self.dim, self.K = dim, n_register
        self.vis_norm = nn.LayerNorm(dim)
        self.state_proj = nn.Linear(7, dim)
        nn.init.normal_(self.state_proj.weight, std=0.02)
        nn.init.zeros_(self.state_proj.bias)
        self.register_emb = nn.Parameter(
            torch.randn(n_register, dim) * 0.02)
        self.register_norm = nn.LayerNorm(dim)
        self.slot = RectifiedFlowSlot(dim, act_dim)
        self.action_norm = nn.LayerNorm(dim)
        self.readout_norm = nn.LayerNorm(dim)
        s = embed_norm / (dim ** 0.5)
        self.log_scale_vis = nn.Parameter(torch.tensor(float(np.log(s))))
        self.log_scale_register = nn.Parameter(
            torch.tensor(float(np.log(s))))
        self.log_scale_action = nn.Parameter(torch.tensor(float(np.log(s))))

    def vis_token(self, obs_std, state_std):
        return self.vis_norm(obs_std + self.state_proj(state_std)) \
            * self.log_scale_vis.exp()

    def register_tokens(self, batch):
        return (self.register_norm(self.register_emb)
                * self.log_scale_register.exp()).unsqueeze(0) \
            .expand(batch, self.K, self.dim)

    def action_token(self, x_t, t):
        return self.action_norm(self.slot.slot_token(x_t, t)) \
            * self.log_scale_action.exp()

    def velocity(self, action_h):
        return self.slot.velocity(self.readout_norm(action_h))


class Phase3DDPWrapper(nn.Module):
    """DDP training forward: special-token assembly + backbone in ONE
    module so DDP allreduces core+special+gate grads together.
    DataParallel is BANNED (Gemini ruling 2026-12-27: broadcasts
    1.67GB params/fwd). DDP allreduce = trainable grads only
    (core 83M fp32 ~332MB, ~166MB fp16-equivalent accounting).
    Eval/step0 use raw model+special on rank0; this wrapper is
    training-forward only. find_unused_parameters=False in BOTH
    arms: unified gate_logit_action enters the graph with a
    0 coefficient (model/phase3_core.py gates()), so no trainable
    param is unused. find_unused=True is BANNED here: velocity/
    readout params are used outside this forward (trainer loss),
    and unused-param graph traversal double-marks them ready
    ("Expected to mark a variable ready only once", Kaggle
    unified crash 2026-12-27; split was fine only because it
    already ran find_unused=False)."""
    def __init__(self, model, special):
        super().__init__()
        self.model, self.special = model, special
    def forward(self, ids, o, s, x_t, t, rounds):
        B = ids.shape[0]
        lang_tok = self.model.embed(ids).float()
        h = torch.cat([lang_tok,
                       self.special.vis_token(o, s).unsqueeze(1),
                       self.special.register_tokens(B),
                       self.special.action_token(x_t, t).unsqueeze(1)],
                      dim=1)
        T = h.shape[1]
        mask = torch.ones(B, T, dtype=torch.long, device=h.device)
        amask = torch.zeros(B, T, dtype=torch.bool, device=h.device)
        amask[:, -1] = True
        y, _info = self.model(h, mask, amask, rounds=rounds,
                              collect_stats=False)
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-mode", default="unified", choices=GATE_MODES)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000,
                    help="optimizer steps")
    ap.add_argument("--batch", type=int, default=64,
                    help="MICRO batch (OOM fix: was 128, step0 OOM)")
    ap.add_argument("--accum", type=int, default=2,
                    help="grad accum micro steps; effective batch = "
                         "batch*accum = 128 default, lr/warmup are "
                         "per optimizer step and unchanged")
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction,
                    default=None, help="legacy bool; overrides mode")
    ap.add_argument("--grad-checkpoint-mode", default="frozen",
                    choices=["all", "frozen", "core", "none"],
                    help="frozen=prelude+coda ckpt, core free (speed "
                         "default: saves recompute on 32/52 passes, "
                         "peak was 4.9/14.56GB with all-ckpt). "
                         "none = max speed if memory fits (probe).")
    ap.add_argument("--eval-max-val", type=int, default=2048,
                    help="val windows per eval (was 8192 hardcoded: "
                         "64 fwd passes/eval, ~half smoke wall). "
                         "2048 = 8 fwd @eval-batch256.")
    ap.add_argument("--gpu-cache", action=argparse.BooleanOptionalAction,
                    default=True, help="resident standardized obs/act/"
                    "state tensors on GPU (~0.52GB fp32), index_select "
                    "instead of numpy fancy-index + H2D per step")
    ap.add_argument("--distributed", action="store_true",
                    help="DDP via torchrun --nproc_per_node=2. "
                    "DataParallel banned (1.67GB broadcast/fwd). "
                    "Auto-on when WORLD_SIZE>1. --batch is PER-RANK "
                    "micro; effective = batch*accum*world_size")
    ap.add_argument("--fused-adamw", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--linear-chunk", type=int, default=16,
                    help="reference gated-delta chunk_size; 0=default64")
    ap.add_argument("--gate-check-step", type=int, default=0,
                    help="inline finite gate (evan 2026-12-27): after "
                         "this many optimizer steps, check loss_nf=0, "
                         "unmanaged=0, params_finite, skipped<=2. "
                         "Pass: continue same run, no restart. Fail: "
                         "print scene and abort (exit 3, both DDP "
                         "ranks). 0=off. Matrix sets 200 on first run "
                         "only; no separate smoke/probe run.")
    ap.add_argument("--probe-only", action="store_true",
                    help="run --steps optimizer steps, write probe.json "
                         "with peak GPU mem, exit before eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr-core", type=float, default=2e-4)
    ap.add_argument("--lr-slot", type=float, default=1e-3)
    ap.add_argument("--lr-coda", type=float, default=0.0,
                    help="0 = coda frozen (default)")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--scaler-init-scale", type=float, default=64.0,
                    help="GradScaler init_scale. Default torch 65536 "
                         "overflowed 7-9/200 smoke steps (loss finite, "
                         "scaler skipped+backoff each time; last "
                         "overflow at scale 256-1024, clean at "
                         "128-512). 64 is below every observed clean "
                         "scale with large fp16 underflow headroom.")
    ap.add_argument("--scaler-growth-interval", type=int, default=100000,
                    help="effectively no scale growth within a run: "
                         "scale only backoffs on overflow, so no "
                         "growth-induced skipped-step confound "
                         "between unified/split arms")
    ap.add_argument("--gate-init-g", type=float, default=0.5)
    ap.add_argument("--shuffle-lang", action="store_true")
    ap.add_argument("--max-lang-len", type=int, default=32)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--dyn-weight", type=float, default=0.0)
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights/Qwen3.5-0.8B"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "data/cache/bridge"))
    ap.add_argument("--out", default="runs/phase3-unified-r8-s0")
    cfg = ap.parse_args()
    assert cfg.dyn_weight == 0.0, "lambda locked 0"
    assert cfg.grad_clip > 0, "grad_clip mandatory (no naked fp16 run)"
    assert cfg.batch >= 8 and cfg.accum >= 1
    if cfg.grad_checkpoint is not None:
        cfg.grad_checkpoint_mode = "all" if cfg.grad_checkpoint else "none"
    # DDP: torchrun sets RANK/WORLD_SIZE/LOCAL_RANK. Single-card and
    # CPU paths unchanged (world=1, no process group).
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = bool(cfg.distributed or world > 1)
    if ddp:
        assert world > 1, "--distributed needs torchrun WORLD_SIZE>1"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        # PHASE3_INIT_METHOD=file:///path overrides TCP store
        # (local VM loopback TCP is intercepted; Kaggle NCCL default)
        torch.distributed.init_process_group(
            "nccl" if torch.cuda.is_available() else "gloo",
            init_method=os.environ.get("PHASE3_INIT_METHOD") or None,
            rank=rank, world_size=world,
            timeout=timedelta(minutes=3))  # OOM rank must not hang peer 30m
    is_main = rank == 0
    print(f"micro_batch {cfg.batch} accum {cfg.accum} world {world} "
          f"rank {rank} effective_batch {cfg.batch * cfg.accum * world} "
          f"grad_checkpoint_mode {cfg.grad_checkpoint_mode} "
          f"linear_chunk {cfg.linear_chunk} ddp {ddp} "
          f"eval_max_val {cfg.eval_max_val} val_every {cfg.val_every}",
          flush=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = (f"cuda:{local_rank}" if torch.cuda.is_available()
              else "cpu")
    # BUGFIX 2026-12-27: device is "cuda:0", so device=="cuda" was
    # False on every GPU run since DDP plumbing landed: autocast OFF,
    # gpu-cache OFF, frozen dtype bf16 on T4 (no bf16 tensor cores),
    # fused AdamW OFF, peak None. That is why single-card probe
    # ck{none,frozen} x batch{128,256,512} ALL OOMed at 14.7GB.
    is_cuda = device.startswith("cuda")
    use_amp = is_cuda
    dim, act_dim, K = 1024, 56, 4

    lat, _lang_meanpool, w, manifest = load_cache(cfg.cache)
    langs, lang_source = load_languages(cfg.cache, manifest)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.weights)
    lang_ids, n_trunc = [], 0
    for text in langs:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) > cfg.max_lang_len:
            n_trunc += 1
            ids = ids[:cfg.max_lang_len]
        assert ids, f"empty instruction: {text!r}"
        lang_ids.append(ids)
    lang_len_ep = np.array([len(x) for x in lang_ids])
    eps_by_len = {}
    for e, ln in enumerate(lang_len_ep):
        eps_by_len.setdefault(int(ln), []).append(e)
    eps_by_len = {k: np.array(v) for k, v in eps_by_len.items()}
    print(f"languages {len(langs)} source {lang_source} len mean "
          f"{lang_len_ep.mean():.1f} max {lang_len_ep.max()} "
          f"truncated {n_trunc}", flush=True)

    val_eps = set(manifest["split"]["val_episode_rows"])
    ep_row = w["episode_row"]
    is_val = np.array([e in val_eps for e in ep_row])
    idx_tr, idx_va = np.where(~is_val)[0], np.where(is_val)[0]
    obs_tr = np.asarray(lat[w["frame_row"][idx_tr]], dtype=np.float32)
    obs_mean, obs_std = obs_tr.mean(0), obs_tr.std(0) + 1e-6
    act = w["action_chunk"].reshape(len(ep_row), -1).astype(np.float32)
    act_mean, act_std = act[idx_tr].mean(0), act[idx_tr].std(0) + 1e-6
    st = w["state"].astype(np.float32)
    st_mean, st_std = st[idx_tr].mean(0), st[idx_tr].std(0) + 1e-6
    print(f"windows tr {len(idx_tr)} va {len(idx_va)} episodes "
          f"{manifest['episodes']} device {device}", flush=True)
    gpu = {}
    if cfg.gpu_cache and is_cuda:
        # standardized window tensors resident: obs 120k x1024 fp32
        # 492MB + act 27MB + state 3MB. Exact same values as CPU path.
        gpu["obs"] = torch.tensor(
            (np.asarray(lat[w["frame_row"]], np.float32) - obs_mean)
            / obs_std, device=device)
        gpu["act"] = torch.tensor((act - act_mean) / act_std,
                                  device=device)
        gpu["state"] = torch.tensor((st - st_mean) / st_std,
                                    device=device)
        gpu["lang_ids"] = {}
        print(f"gpu_cache obs {gpu['obs'].shape} "
              f"{gpu['obs'].numel()*4/1e6:.0f}MB resident", flush=True)

    model = PreludeLoopCoda(
        path=cfg.weights, core_layers=CORE_LAYERS, gate_mode=cfg.gate_mode,
        gate_init_g=cfg.gate_init_g,
        dtype_frozen=torch.float16 if is_cuda else torch.bfloat16,
        dtype_core=torch.float32,
        coda_trainable=cfg.lr_coda > 0,
        grad_checkpoint=cfg.grad_checkpoint_mode,
        linear_chunk=cfg.linear_chunk,
        assume_no_padding=True).to(device)
    with torch.no_grad():
        embed_norm = float(model.embed.weight.float().norm(dim=1).mean())
    special = SpecialTokens(dim, K, act_dim, embed_norm).to(device)
    counts = model.param_counts()
    # Gemini ruling: frozen stages must carry NO weight grad / Adam
    # state. Activations still pass grad to core (normal, required).
    frozen_ok = {
        "embed": not any(p.requires_grad
                         for p in model.embed.parameters()),
        "prelude": not any(p.requires_grad
                           for p in model.prelude.parameters()),
        "coda": not any(p.requires_grad
                        for p in model.coda.parameters()),
        "final_norm": not any(p.requires_grad
                              for p in model.final_norm.parameters()),
        "core_all_trainable": all(p.requires_grad
                                  for p in model.core.parameters()),
    }
    print(f"FROZEN_ASSERT {json.dumps(frozen_ok)}", flush=True)
    assert frozen_ok["embed"] and frozen_ok["prelude"] \
        and frozen_ok["final_norm"] and frozen_ok["core_all_trainable"]
    assert frozen_ok["coda"] or cfg.lr_coda > 0
    core_params = [p for p in model.core.parameters() if p.requires_grad]
    coda_params = [p for p in model.coda.parameters() if p.requires_grad]
    gate_params = [model.gate_logit, model.gate_logit_action]
    groups = [{"params": core_params, "lr": cfg.lr_core},
              {"params": list(special.parameters()) + gate_params,
               "lr": cfg.lr_slot}]
    if coda_params:
        groups.append({"params": coda_params, "lr": cfg.lr_coda})
    try:
        opt = torch.optim.AdamW(groups, weight_decay=0.0,
                                fused=bool(cfg.fused_adamw
                                           and is_cuda))
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(groups, weight_decay=0.0)
    # DDP wrap AFTER optimizer param refs taken (same param objects).
    ddp_fwd = None
    if ddp:
        ddp_fwd = torch.nn.parallel.DistributedDataParallel(
            Phase3DDPWrapper(model, special),
            device_ids=[local_rank] if device.startswith("cuda")
            else None,
            # Both arms: every trainable param in graph (unified
            # gate_logit_action via 0-coefficient term). Never True:
            # velocity/readout used outside DDP forward -> reducer
            # double-marks them ready and backward crashes.
            find_unused_parameters=False,
            broadcast_buffers=False,  # no trainable buffers; skip sync
            bucket_cap_mb=100)  # 83M grads: fewer allreduce buckets
        print(f"DDP world {world} rank {rank} device {device}",
              flush=True)
    if rank:
        torch.manual_seed(cfg.seed + 1000 * rank)  # decorrelate eps/t
    warm = min(cfg.warmup, max(1, cfg.steps // 10))

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, cfg.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp, init_scale=cfg.scaler_init_scale,
        growth_interval=cfg.scaler_growth_interval)
    named_groups = [core_params, list(special.parameters()), gate_params]
    if coda_params:
        named_groups.append(coda_params)
    n_train = sum(p.numel() for g in groups for p in g["params"])
    print(f"params embed {counts['embed']/1e6:.0f}M prelude "
          f"{counts['prelude']/1e6:.0f}M core {counts['core']/1e6:.1f}M "
          f"coda {counts['coda']/1e6:.0f}M trainable {n_train/1e6:.1f}M "
          f"embed_norm {embed_norm:.3f}", flush=True)
    os.makedirs(cfg.out, exist_ok=True)

    def make_batches(idx, shuffle_chunks=True, bs=None, epoch=0):
        """Length-grouped batches: same instruction length, zero padding.
        Local rng seeded by epoch: identical list on every DDP rank
        regardless of per-rank rng consumption (shuffle-lang etc)."""
        bs = bs or cfg.batch
        lrng = np.random.default_rng(cfg.seed + 10000 * (epoch + 1))
        batches = []
        for ln in np.unique(lang_len_ep[ep_row[idx]]):
            group = idx[lang_len_ep[ep_row[idx]] == ln].copy()
            lrng.shuffle(group)
            for i in range(0, len(group), bs):
                b = group[i:i + bs]
                if len(b) >= min(8, bs):  # drop tiny tail
                    batches.append(b)
        if shuffle_chunks:
            lrng.shuffle(batches)
        return batches

    def forward(sel, eps=None, t=None, shuffle_lang=False, trace=False,
                collect_stats=True, raw=False):
        eps_row = ep_row[sel]
        if shuffle_lang:
            # same-length replacement from another episode: breaks
            # instruction<->action correspondence, keeps zero padding
            eps_row = np.array([
                rng.choice(eps_by_len[lang_len_ep[e]]) for e in eps_row])
        assert len(set(lang_len_ep[eps_row].tolist())) == 1, \
            "length-grouped batch violated"
        if gpu:
            ln = int(lang_len_ep[eps_row[0]])
            ids_all = gpu["lang_ids"].get(ln)
            if ids_all is None:
                rows = [lang_ids[e] if lang_len_ep[e] == ln
                        else [0] * ln for e in range(len(lang_ids))]
                ids_all = torch.tensor(rows, dtype=torch.long,
                                       device=device)
                gpu["lang_ids"][ln] = ids_all
            sel_t = torch.tensor(sel, dtype=torch.long, device=device)
            eps_t = torch.tensor(eps_row, dtype=torch.long,
                                 device=device)
            ids = ids_all.index_select(0, eps_t)
            o = gpu["obs"].index_select(0, sel_t)
            s = gpu["state"].index_select(0, sel_t)
            a = gpu["act"].index_select(0, sel_t)
        else:
            ids = torch.tensor([lang_ids[e] for e in eps_row],
                               dtype=torch.long, device=device)
            o = torch.tensor(
                (np.asarray(lat[w["frame_row"][sel]], np.float32)
                 - obs_mean) / obs_std, device=device)
            s = torch.tensor((st[sel] - st_mean) / st_std, device=device)
            a = torch.tensor((act[sel] - act_mean) / act_std,
                             device=device)
        lang_tok = model.embed(ids).float()
        x_t, v_star, t = RectifiedFlowSlot.make_target(a, t=t, eps=eps)
        B = len(sel)
        h = torch.cat([lang_tok,
                       special.vis_token(o, s).unsqueeze(1),
                       special.register_tokens(B),
                       special.action_token(x_t, t).unsqueeze(1)], dim=1)
        T = h.shape[1]
        mask = torch.ones(B, T, dtype=torch.long, device=device)
        amask = torch.zeros(B, T, dtype=torch.bool, device=device)
        amask[:, -1] = True
        if trace or collect_stats or raw:
            # stats/trace/eval path: raw model, no DDP collective.
            # NEVER use for a training step: grads would not allreduce
            # and ranks would diverge (step0 stats are pre-loop no_grad).
            out, info = model(h, mask, amask, rounds=cfg.rounds,
                              return_trace=trace,
                              collect_stats=collect_stats)
        elif ddp_fwd is not None:
            out = ddp_fwd(ids, o, s, x_t, t, cfg.rounds)
            info = {"rel_updates": []}
        else:
            out, info = model(h, mask, amask, rounds=cfg.rounds,
                              return_trace=False, collect_stats=False)
        return out, info, x_t, v_star, t, a, s

    @torch.no_grad()
    def evaluate(probes=True, shuffle_lang=False, max_val=None):
        max_val = cfg.eval_max_val if max_val is None else max_val
        model.eval(); special.eval()
        batches = make_batches(idx_va[:max_val], shuffle_chunks=False, epoch=999,
                               bs=cfg.eval_batch)
        losses, n = 0.0, 0
        first = None
        for bi_, sel in enumerate(batches):
            g = torch.Generator(device=device).manual_seed(999)
            eps = torch.randn(len(sel), act_dim, generator=g, device=device)
            t = torch.rand(len(sel), 1, generator=g, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16,
                                    enabled=use_amp):
                out, info, x_t, v_star, t, a, s = forward(
                    sel, eps=eps, t=t, shuffle_lang=shuffle_lang,
                    trace=(bi_ == 0), collect_stats=(bi_ == 0),
                    raw=True)
                loss = TF.mse_loss(special.velocity(out[:, -1].float()),
                                   v_star)
            losses += float(loss) * len(sel); n += len(sel)
            if first is None:
                trace = info["trace"]
                first = (info, trace, a, s, v_star, x_t, t)
        info, trace, a, s, v_star, x_t, t = first
        av = [float(TF.mse_loss(special.velocity(tr[:, -1].float()),
                                v_star)) for tr in trace[1:]]
        aa = [float(TF.mse_loss(x_t + (1 - t) * special.velocity(
            tr[:, -1].float()), a)) for tr in trace[1:]]
        probe_out = {}
        if probes:
            L = trace[0].shape[1] - 6
            feats = {"vis": lambda tr: tr[:, L],
                     "register_mean": lambda tr: tr[:, L + 1:L + 5].mean(1),
                     "action_slot": lambda tr: tr[:, -1]}
            for fname, fn in feats.items():
                probe_out[fname] = {
                    tname: [probe_r2_split(fn(tr), y) for tr in trace]
                    for tname, y in [("state", s), ("action", a[:, :7])]}
        model.train(); special.train()
        return {"val_loss": losses / n,
                "zero_velocity_floor": float((v_star ** 2).mean()),
                "std_v_target": float(v_star.std()),
                "floor_note": "first val batch, eps seed 999",
                "anytime_velocity_mse": av, "anytime_action_mse": aa,
                "rel_updates": info["rel_updates"],
                "delta_norms": info["delta_norms"],
                "core_h_norms": info["core_h_norms"],
                "probe_r2": probe_out,
                "residual_norms": measure.residual_norms(trace),
                "adjacent_cosine": measure.adjacent_cosine(trace),
                "norm_ratios": measure.norm_ratios(trace),
                **model.gate_report(cfg.rounds)}

    def agg_max(vals):
        """Cross-rank MAX for counts/peak (gate uses worst rank)."""
        if not ddp:
            return vals
        t = torch.tensor([float(v) for v in vals], device=device)
        torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.MAX)
        return [type(v)(x) if not isinstance(v, float) else float(x)
                for v, x in zip(vals, t.tolist())]
    epoch = [0]
    def rank_batches():
        # identical list on all ranks (epoch-seeded); partition it
        all_b = make_batches(idx_tr, epoch=epoch[0])
        epoch[0] += 1
        return all_b[rank::world] if world > 1 else all_b
    batches = rank_batches()
    # step0 rel_updates: pre-loop no_grad raw forward. Doing this on
    # the first training micro (old code) bypassed DDP allreduce and
    # diverged ranks after step0.
    step0_info = None
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.float16,
                                enabled=use_amp):
            _o, _info, *_ = forward(batches[0],
                                    shuffle_lang=cfg.shuffle_lang,
                                    collect_stats=True, raw=True)
        step0_info = {k: _info[k] for k in
                      ("rel_updates", "delta_norms", "core_h_norms")}
        print("STEP0 rel_updates",
              [round(x, 4) for x in _info["rel_updates"]],
              "g_context", round(_info["g_context"], 4),
              "g_action", round(_info["g_action"], 4), flush=True)
    model.train(); special.train()
    bi = 0
    samples_seen = 0
    losses, val_hist, step_times = [], [], []
    grad_peak, grad_peak_step, clip_steps = 0.0, -1, 0
    loss_nf = grad_nf = overflow = 0
    skipped_steps = grad_nf_managed = grad_nf_unmanaged = 0
    group_nf = [0] * len(named_groups)  # core/special/gate[/coda]
    scaler_min = float("inf")
    gate_result = None
    t0 = time.time()
    with open(os.path.join(cfg.out, "train.jsonl" if is_main else f"train.rank{rank}.jsonl"), "w") as log:
        for step in range(cfg.steps):  # optimizer steps
            ts = time.time()
            opt.zero_grad()
            micro_losses, info = [], None
            for _micro in range(cfg.accum):
                if bi >= len(batches):
                    batches = rank_batches(); bi = 0
                sel = batches[bi]; bi += 1
                samples_seen += len(sel)
                with torch.amp.autocast("cuda", dtype=torch.float16,
                                        enabled=use_amp):
                    out, info, x_t, v_star, t, a, s = forward(
                        sel, shuffle_lang=cfg.shuffle_lang,
                        collect_stats=False)
                    loss = TF.mse_loss(
                        special.velocity(out[:, -1].float()), v_star)
                # mean over micro batches: effective-batch gradient.
                # Micro batches are length-grouped and near-equal size
                # (tail >=8 dropped below that), so unweighted mean
                # matches batch128 gradient up to tail-size jitter.
                scaler.scale(loss / cfg.accum).backward()
                micro_losses.append(float(loss.detach()))
                loss_nf += int(not np.isfinite(micro_losses[-1]))
            ostep = optimizer_step(opt, sched, scaler, named_groups,
                                cfg.grad_clip)
            gn = ostep["gn"]
            clip_steps += int(np.isfinite(gn) and gn > cfg.grad_clip)
            overflow += int(ostep["scale_after"] < ostep["scale_before"])
            skipped_steps += int(ostep["skipped"])
            scaler_min = min(scaler_min, ostep["scale_after"])
            for i, ggn in enumerate(ostep["group_gns"]):
                group_nf[i] += int(not np.isfinite(ggn))
            if np.isfinite(gn):
                if gn > grad_peak:
                    grad_peak, grad_peak_step = gn, step
            else:
                grad_nf += 1
                # managed = scaler skipped the step (params untouched);
                # unmanaged = nonfinite grads reached the optimizer
                if ostep["skipped"]:
                    grad_nf_managed += 1
                else:
                    grad_nf_unmanaged += 1
            # no explicit synchronize: optimizer_step float(gn)
            # already syncs once/step; extra sync only stalls launch
            step_times.append(time.time() - ts)
            losses.append(float(np.mean(micro_losses)))
            rec = {"step": step, "train_loss": losses[-1],
                   "grad_norm_preclip": gn,
                   "grad_norm_groups": ostep["group_gns"],
                   "scaler_scale": ostep["scale_after"],
                   "skipped": ostep["skipped"]}
            if step == 0:
                rec["rel_updates"] = step0_info["rel_updates"]
                rec.update(model.gate_report(cfg.rounds))
            if (cfg.gate_check_step and not cfg.probe_only
                    and step == cfg.gate_check_step - 1):
                # Inline finite gate: counts aggregated worst-rank so
                # BOTH ranks take the same branch (collective-safe).
                with torch.no_grad():
                    param_nf_gate = int(sum(
                        int((~torch.isfinite(p)).sum())
                        for plist in named_groups for p in plist))
                (g_loss_nf, g_unmanaged, g_managed, g_skipped,
                 g_param_nf, g_peak) = agg_max([
                    loss_nf, grad_nf_unmanaged, grad_nf_managed,
                    skipped_steps, param_nf_gate,
                    torch.cuda.max_memory_allocated() / 1e6
                    if is_cuda else 0.0])
                gate_result = {
                    "gate_step": cfg.gate_check_step,
                    "loss_nf": int(g_loss_nf),
                    "grad_nf_unmanaged": int(g_unmanaged),
                    "grad_nf_managed": int(g_managed),
                    "skipped": int(g_skipped),
                    "params_finite": int(g_param_nf) == 0,
                    "param_nonfinite_count": int(g_param_nf),
                    "grad_peak": grad_peak,
                    "grad_nonfinite_by_group": {
                        name: group_nf[i] for i, name in enumerate(
                            ["core", "special", "gate", "coda"]
                            [:len(group_nf)])},
                    "scaler_scale": scaler.get_scale(),
                    "peak_gpu_mem_mb": float(g_peak),
                    "step0_rel_updates": step0_info["rel_updates"],
                    **model.gate_report(cfg.rounds)}
                gate_result["pass"] = finite_gate_pass(
                    gate_result["loss_nf"],
                    gate_result["grad_nf_unmanaged"],
                    gate_result["params_finite"],
                    gate_result["skipped"])
                rec["gate_check"] = gate_result
                if is_main:
                    with open(os.path.join(cfg.out, "gate200.json"),
                              "w") as f:
                        json.dump(gate_result, f, indent=1)
                print("GATE200_PASS" if gate_result["pass"]
                      else "GATE200_FAIL",
                      json.dumps(gate_result), flush=True)
                if not gate_result["pass"]:
                    # Scene dump, then abort. Eval is raw/no-collective
                    # per rank; wrap: params may already be nonfinite.
                    try:
                        ev_gate = evaluate(probes=False,
                                           shuffle_lang=cfg.shuffle_lang)
                        scene = {k: ev_gate[k] for k in (
                            "val_loss", "zero_velocity_floor",
                            "std_v_target", "rel_updates",
                            "g_context", "g_action")}
                    except Exception as e:  # scene must not mask abort
                        scene = {"eval_error": repr(e)}
                    print("GATE200_SCENE", json.dumps(
                        {"rank": rank, **scene}), flush=True)
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    if ddp:
                        torch.distributed.barrier()
                        torch.distributed.destroy_process_group()
                    raise SystemExit(3)
            if cfg.probe_only:
                log.write(json.dumps(rec) + "\n")
                continue
            if step % cfg.val_every == 0 or step == cfg.steps - 1:
                ev = evaluate(probes=False,
                              shuffle_lang=cfg.shuffle_lang)
                rec["val_loss"] = ev["val_loss"]
                val_hist.append({"step": step, "val_loss": ev["val_loss"],
                                 "train_loss": losses[-1]})
                print(f"step {step} train {losses[-1]:.4f} val "
                      f"{ev['val_loss']:.4f} g_context {ev['g_context']:.4f} "
                      f"g_action {ev['g_action']:.4f} grad {gn:.3f}",
                      flush=True)
            log.write(json.dumps(rec) + "\n")
    if cfg.probe_only:
        steady = step_times[5:] if len(step_times) > 5 else step_times
        probe = {"micro_batch": cfg.batch, "accum": cfg.accum,
                 "world_size": world, "ddp": ddp,
                 "effective_batch": cfg.batch * cfg.accum * world,
                 "grad_checkpoint_mode": cfg.grad_checkpoint_mode,
                 "samples_seen": int(samples_seen),
                 "avg_batch": float(samples_seen / max(1, cfg.steps)),
                 "samples_per_sec": float(
                     samples_seen / max(1e-9, sum(step_times))),
                 "samples_per_sec_steady": float(
                     cfg.batch * cfg.accum * world
                     / np.median(steady)),
                 "linear_chunk": cfg.linear_chunk,
                 "steps": cfg.steps,
                 "train_loss": losses,
                 "grad_norm_peak_preclip": grad_peak,
                 "loss_nonfinite_steps": loss_nf,
                 "grad_nonfinite_steps": grad_nf,
                 "grad_nonfinite_managed_steps": grad_nf_managed,
                 "grad_nonfinite_unmanaged_steps": grad_nf_unmanaged,
                 "skipped_steps": skipped_steps,
                 "fp16_overflow_steps": overflow,
                 "scaler_init_scale": cfg.scaler_init_scale,
                 "step0": step0_info,
                 "ms_per_step_median": float(np.median(step_times) * 1000),
                 "ms_per_step_median_steady": float(
                     np.median(steady) * 1000),
                 "step_times_ms": [round(x * 1000, 1)
                                   for x in step_times],
                 "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated()
                                     / 1e6 if is_cuda else None),
                 "device": device}
        if ddp:
            (probe["loss_nonfinite_steps"],
             probe["grad_nonfinite_unmanaged_steps"],
             probe["skipped_steps"],
             probe["peak_gpu_mem_mb"]) = agg_max([
                probe["loss_nonfinite_steps"],
                probe["grad_nonfinite_unmanaged_steps"],
                probe["skipped_steps"],
                probe["peak_gpu_mem_mb"] or 0.0])
            probe["samples_seen"] = int(probe["samples_seen"] * world)
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
        if not is_main:
            return
        with open(os.path.join(cfg.out, "probe.json"), "w") as f:
            json.dump(probe, f, indent=1)
        print("PROBE", json.dumps(probe), flush=True)
        return
    with torch.no_grad():
        param_nf = int(sum(int((~torch.isfinite(p)).sum())
                           for plist in named_groups for p in plist))
    final = evaluate(shuffle_lang=cfg.shuffle_lang)
    eval_shuffle = evaluate(probes=False, shuffle_lang=True)
    best = min(val_hist, key=lambda r: r["val_loss"])
    cfgd = vars(cfg)
    result = {"metric_definitions": METRIC_DEFS, **hashes(cfgd),
              "config": cfgd, "core_layers": list(CORE_LAYERS),
              "best_val_loss": best["val_loss"], "best_val_step": best["step"],
              "final_val_loss": final["val_loss"],
              "eval_shuffle_lang_val_loss": eval_shuffle["val_loss"],
              "zero_velocity_floor": final["zero_velocity_floor"],
              "std_v_target": final["std_v_target"],
              "step0": step0_info,
              "gate_check": gate_result,
              "grad_norm_peak_preclip": grad_peak,
              "grad_norm_peak_step": grad_peak_step,
              "grad_clip": cfg.grad_clip, "clip_steps": clip_steps,
              "loss_nonfinite_steps": loss_nf,
              "grad_nonfinite_steps": grad_nf,
              "grad_nonfinite_managed_steps": grad_nf_managed,
              "grad_nonfinite_unmanaged_steps": grad_nf_unmanaged,
              "skipped_steps": skipped_steps,
              "grad_nonfinite_by_group": {
                  name: group_nf[i] for i, name in enumerate(
                      ["core", "special", "gate", "coda"][:len(group_nf)])},
              "params_finite": param_nf == 0,
              "param_nonfinite_count": param_nf,
              "fp16_overflow_steps": overflow,
              "scaler_init_scale": cfg.scaler_init_scale,
              "scaler_scale_final": scaler.get_scale(),
              "scaler_scale_min": scaler_min if np.isfinite(scaler_min)
              else None,
              "effective_batch": cfg.batch * cfg.accum * world,
              "world_size": world, "ddp": ddp,
              "frozen_assert": frozen_ok,
              "samples_seen": int(samples_seen),
              "dynamics_class": dynamics_class(final),
              "params": counts, "params_trainable": n_train,
              "windows_train": int(len(idx_tr)),
              "windows_val": int(len(idx_va)),
              "episodes": manifest["episodes"],
              "lang_source": lang_source,
              "lang_len_mean": float(lang_len_ep.mean()),
              "lang_len_max": int(lang_len_ep.max()),
              "lang_truncated": n_trunc,
              "train_loss_first50": float(np.mean(losses[:50])),
              "train_loss_last50": float(np.mean(losses[-50:])),
              "val_history": val_hist, "final_val": final,
              "seconds": time.time() - t0,
              "ms_per_step_median": float(np.median(step_times) * 1000),
              "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() / 1e6
                                  if is_cuda else None),
              "device": device, "amp_fp16": use_amp}
    if ddp:
        (result["loss_nonfinite_steps"],
         result["grad_nonfinite_unmanaged_steps"],
         result["grad_nonfinite_managed_steps"],
         result["skipped_steps"],
         result["peak_gpu_mem_mb"]) = agg_max([
            result["loss_nonfinite_steps"],
            result["grad_nonfinite_unmanaged_steps"],
            result["grad_nonfinite_managed_steps"],
            result["skipped_steps"],
            result["peak_gpu_mem_mb"] or 0.0])
        result["samples_seen"] = int(result["samples_seen"] * world)
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if not is_main:
        print(f"RESULT rank{rank} done (rank0 writes)", flush=True)
        return
    with open(os.path.join(cfg.out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(cfg.out, "done.json"), "w") as f:
        json.dump({"done": True, "best_val_loss": best["val_loss"],
                   "final_val_loss": final["val_loss"],
                   "config_hash": result["config_hash"],
                   "code_hash": result["code_hash"]}, f)
    torch.save({"core": {k: v.half() for k, v in
                         model.core.state_dict().items()},
                "gates": {"gate_logit": model.gate_logit.detach(),
                          "gate_logit_action":
                          model.gate_logit_action.detach()},
                "special": special.state_dict(), "config": cfgd},
               os.path.join(cfg.out, "checkpoint.pt"))
    print("RESULT", cfg.gate_mode, "R", cfg.rounds, "seed", cfg.seed,
          "shuffle" if cfg.shuffle_lang else "",
          "best", round(best["val_loss"], 4),
          "final", round(final["val_loss"], 4),
          "eval_shuffle", round(eval_shuffle["val_loss"], 4),
          "floor", round(final["zero_velocity_floor"], 3),
          "std_v", round(final["std_v_target"], 4),
          "g_context", round(final["g_context"], 4),
          "g_action", round(final["g_action"], 4),
          "grad_peak", round(grad_peak, 3), flush=True)


if __name__ == "__main__":
    main()
