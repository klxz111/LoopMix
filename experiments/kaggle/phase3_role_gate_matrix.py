"""Phase 3 PREP matrix (NOT launched; awaiting evan instruction).

Core contrast: unified g vs split g_think/g_action, Qwen layer-group
backbone + LoRA, R=8, 3 seeds, 2 arms = 6 runs. 4000 steps batch64
(same as Phase 2). done.json resume per run. Summary + pre-registered
verdict printed; mixed code_hash refuses verdict.

Pre-registered verdict (best_val velocity MSE, split vs unified):
  split wins  : diff < -max(pooled_std, 0.02) and no collapse in split
                -> roles compete for stiffness; separate g needed.
                    Check g_think vs g_action separation as mechanism.
  tie         : |diff| <= max(pooled_std, 0.02)
                -> one global damping suffices at R8; stiffness not
                    role-contested (or gate split not the lever).
  split loses : diff > +max(pooled_std, 0.02) or split collapses
                -> extra freedom hurts (optimization / co-adaptation
                    broken); unified g is the right constraint.
Reference (not same backbone, do not rank against): Phase2 gated+euler
R8 best 1.093+-0.005, floor 1.895, std_v 1.3765.
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["unified", "split"]
SEEDS = [0, 1, 2]
ROUNDS = 8


def main():
    cache = os.environ.get("BRIDGE_CACHE",
                           os.path.join(ROOT, "data/cache/bridge"))
    assert os.path.isdir(cache), f"bridge cache missing: {cache} " \
        "(restore Version2 output or re-run phase2_preencode ~23min)"
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            out = os.path.join(ROOT, f"runs/phase3prep-{arm}-r{ROUNDS}-s{seed}")
            if os.path.exists(os.path.join(out, "done.json")):
                print("skip done", out, flush=True)
            else:
                cmd = [sys.executable, os.path.join(ROOT, "train_phase3_prep.py"),
                       "--gate-mode", arm, "--backbone", "qwen",
                       "--qwen-layers", "20,21,22,23", "--lora-r", "8",
                       "--think-slots", "4", "--rounds", str(ROUNDS),
                       "--steps", "4000", "--batch", "64",
                       "--seed", str(seed), "--cache", cache, "--out", out]
                print(" ".join(cmd), flush=True)
                subprocess.run(cmd, check=True, cwd=ROOT)
            with open(os.path.join(out, "result.json")) as f:
                results.setdefault(arm, []).append(json.load(f))
    hashes = {r["code_hash"] for rs in results.values() for r in rs}
    summary = {"matrix": "phase3prep_role_gate", "rounds": ROUNDS,
               "mixed_code_versions": len(hashes) > 1, "arms": {}}
    for arm, rs in results.items():
        best = np.array([r["best_val_loss"] for r in rs])
        final = np.array([r["final_val_loss"] for r in rs])
        summary["arms"][arm] = {
            "best_mean": float(best.mean()), "best_std": float(best.std()),
            "final_mean": float(final.mean()), "final_std": float(final.std()),
            "g_think": [r["final_val"]["g_think"] for r in rs],
            "g_action": [r["final_val"]["g_action"] for r in rs],
            "dynamics": [r["dynamics_class"] for r in rs],
            "grad_peak": [r["grad_norm_peak"] for r in rs],
            "floor": rs[0]["zero_velocity_floor"],
            "std_v": rs[0]["std_v_target"]}
        a = summary["arms"][arm]
        print(f"{arm}: best {a['best_mean']:.4f}+-{a['best_std']:.4f} "
              f"final {a['final_mean']:.4f}+-{a['final_std']:.4f} "
              f"g_think {np.round(a['g_think'],4)} "
              f"g_action {np.round(a['g_action'],4)} dyn {a['dynamics']} "
              f"floor {a['floor']:.4f} std_v {a['std_v']:.4f}", flush=True)
    if summary["mixed_code_versions"]:
        summary["verdict"] = "REFUSED: mixed code_hash"
    else:
        u, s = summary["arms"]["unified"], summary["arms"]["split"]
        diff = s["best_mean"] - u["best_mean"]
        pooled = float(np.sqrt((u["best_std"]**2 + s["best_std"]**2) / 2))
        thresh = max(pooled, 0.02)
        if diff < -thresh and "collapse" not in s["dynamics"]:
            verdict = "SPLIT WINS: roles compete for stiffness"
        elif diff > thresh or "collapse" in s["dynamics"]:
            verdict = "SPLIT LOSES: unified constraint is right"
        else:
            verdict = "TIE: one global damping suffices at R8"
        summary["verdict"] = verdict
        summary["diff_split_minus_unified"] = diff
        summary["pooled_std"] = pooled
        print("VERDICT", verdict, f"diff {diff:+.4f} pooled {pooled:.4f}",
              flush=True)
    with open(os.path.join(ROOT, "runs/phase3prep_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("PHASE3PREP_MATRIX_DONE 6 runs", flush=True)


if __name__ == "__main__":
    main()
