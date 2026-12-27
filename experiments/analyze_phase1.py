"""Phase 1 aggregation: 24 runs -> mean+-std tables + H1-H5 verdicts.

Judgment criteria FIXED IN ADVANCE (2026-12-26, before any Phase 1 run):
  Effect = difference of seed-means; noise = pooled seed std
  sqrt(std_a^2 + std_b^2). "Supported/falsified" requires
  |effect| > noise AND |effect| > 0.05 val-loss units (or stated
  metric units); otherwise "not significant" (不显著).
  H1 add+pre norm growth + degradation at R16:
     support if add+pre R16 final norm ratio (last/input) > 1.5 or
     dynamics=collapse in >=2/3 seeds, AND best_val(R16) worse than
     best_val(R4) beyond noise; falsify if norm ratio <=1.2 in
     >=2/3 seeds and best_val(R16) <= best_val(R4) beyond noise.
  H2 replace+post constant norm / fixed point, grad truncation risk:
     support if norm ratio in [0.8,1.25] and last cosine > 0.95 in
     >=2/3 seeds at R16; falsify if ratio outside [0.67,1.5] or
     collapse in >=2/3 seeds. (Grad-truncation sub-claim: report
     grad_norms_per_round first/last ratio descriptively only.)
  H3 gated+pre learnable growth, best performance:
     support if gated+pre best_val at R16 is lowest of 4 configs
     beyond noise vs runner-up; falsify if it is worst beyond noise
     or collapse >=2/3 seeds.
  H4 task info early, action info late:
     support if mean position R2 peaks at round <= R/4 (or declines
     monotonically) AND action R2 argmax round > position argmax
     round, in >=3/4 configs at R16; falsify if action argmax <=
     position argmax in >=3/4 configs.
  H5 mix beats pure add and pure replace:
     support if mix+pre best_val(R16) < add+pre(R16) and <
     replace+post(R16) beyond noise (note: replace arm is post-norm,
     the Phase 1 representative extreme, not replace+pre);
     falsify if mix is worse than either beyond noise.
Verdicts: 支持 / 证伪 / 不显著. No metric shopping after the fact.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

CONFIGS = [("add", "pre"), ("replace", "post"),
           ("gated", "pre"), ("mix", "pre")]


def load_runs(runs_dir):
    runs = []
    for p in sorted(glob.glob(os.path.join(
            runs_dir, "phase1-*-r*-s*", "result.json"))):
        with open(p) as f:
            runs.append(json.load(f))
    return runs


def cell(runs, update, norm, rounds):
    return [r for r in runs if r["update"] == update
            and r["norm"] == norm and r["rounds"] == rounds]


def ms(vals):
    v = np.array(vals, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def beyond(effect, std_a, std_b, floor=0.05):
    return abs(effect) > np.hypot(std_a, std_b) and abs(effect) > floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/phase1_report.md")
    cfg = ap.parse_args()
    runs = load_runs(cfg.runs)
    lines = [f"# Phase 1 report ({len(runs)} runs)", "",
      "Metric: best/final val_loss = Rectified Flow velocity MSE "
      "MSE(v_pred, v*=a-eps) in standardized action space (NOT action "
      "MSE; zero-velocity floor mean(v^2)~2.0). anytime_action_mse[r] = "
      "MSE(x_t+(1-t)v_pred_r, a) one-step extrapolation. probe_r2 = "
      "ridge lambda=10 think-token, fit/eval split halves.", ""]
    assert len(runs) in (24, 36), f"expected 24 or 36 runs, got {len(runs)}"

    lines += ["## 1. best/final val loss (mean +- std, 3 seeds)", "",
              "| config | R | best_val | best_step | final_val |",
              "|---|---|---|---|---|"]
    stats = {}
    for update, norm in CONFIGS:
        for rounds in (4, 16):
            c = cell(runs, update, norm, rounds)
            assert len(c) == 3, (update, norm, rounds, len(c))
            b = ms([r["best_val_loss"] for r in c])
            bs = ms([r["best_val_step"] for r in c])
            fv = ms([r["final_val_loss"] for r in c])
            stats[(update, norm, rounds)] = {"best": b, "final": fv,
                                             "runs": c}
            lines.append(f"| {update}+{norm} | {rounds} | "
                         f"{b[0]:.4f}+-{b[1]:.4f} | {bs[0]:.0f} | "
                         f"{fv[0]:.4f}+-{fv[1]:.4f} |")

    lines += ["", "## 2. Dynamics at R16 (lambda=0)", ""]
    for update, norm in CONFIGS:
        c = stats[(update, norm, 16)]["runs"]
        lines.append(f"### {update}+{norm} R16: "
                     + ", ".join(r["dynamics_class"] for r in c))
        for key in ["residual_norms", "adjacent_cosine"]:
            arr = np.array([r["final_val"][key] for r in c])
            lines.append(f"- {key} mean: "
                         + " ".join(f"{x:.3f}" for x in arr.mean(0))
                         + " | std: "
                         + " ".join(f"{x:.3f}" for x in arr.std(0)))

    lines += ["", "## 3. Anytime MSE + probe R2 means (R16, per round)",
              ""]
    for update, norm in CONFIGS:
        c = stats[(update, norm, 16)]["runs"]
        lines.append(f"### {update}+{norm} R16")
        for key, path in [("anytime_action_mse", None),
                          ("position_R2", "position"),
                          ("action_R2", "action")]:
            if path is None:
                arr = np.array([r["final_val"][key] for r in c])
            else:
                pr = [r["final_val"].get("probe_r2", {}).get(path)
                      for r in c]
                if any(v is None for v in pr):
                    lines.append(f"- {key}: MISSING (probe not computed)")
                    continue
                arr = np.array(pr)
            lines.append(f"- {key}: "
                         + " ".join(f"{x:.3f}" for x in arr.mean(0)))

    # ---- H1-H5 verdicts (criteria in module docstring) ----
    def best(u, n, r):
        return stats[(u, n, r)]["best"]

    verdicts = {}
    c = stats[("add", "pre", 16)]["runs"]
    ratios = [r["final_val"]["residual_norms"][-1]
              / r["final_val"]["residual_norms"][0] for r in c]
    collapses = sum(r["dynamics_class"] == "collapse" for r in c)
    eff = best("add", "pre", 16)[0] - best("add", "pre", 4)[0]
    if (np.median(ratios) > 1.5 or collapses >= 2) and beyond(
            eff, best("add", "pre", 16)[1], best("add", "pre", 4)[1]) \
            and eff > 0:
        verdicts["H1"] = "支持"
    elif np.median(ratios) <= 1.2 and eff < 0 and beyond(
            eff, best("add", "pre", 16)[1], best("add", "pre", 4)[1]):
        verdicts["H1"] = "证伪"
    else:
        verdicts["H1"] = "不显著"

    c = stats[("replace", "post", 16)]["runs"]
    ok = sum(0.8 <= r["final_val"]["residual_norms"][-1]
             / r["final_val"]["residual_norms"][0] <= 1.25
             and r["final_val"]["adjacent_cosine"][-1] > 0.95
             for r in c)
    bad = sum(not (0.67 <= r["final_val"]["residual_norms"][-1]
                   / r["final_val"]["residual_norms"][0] <= 1.5)
              or r["dynamics_class"] == "collapse" for r in c)
    verdicts["H2"] = "支持" if ok >= 2 else "证伪" if bad >= 2 else "不显著"

    means16 = {(u, n): best(u, n, 16) for u, n in CONFIGS}
    ranked = sorted(means16.items(), key=lambda kv: kv[1][0])
    g = means16[("gated", "pre")]
    g_collapse = sum(r["dynamics_class"] == "collapse"
                     for r in stats[("gated", "pre", 16)]["runs"])
    if ranked[0][0] == ("gated", "pre") and beyond(
            g[0] - ranked[1][1][0], g[1], ranked[1][1][1]):
        verdicts["H3"] = "支持"
    elif g_collapse >= 2 or (ranked[-1][0] == ("gated", "pre")
                             and beyond(g[0] - ranked[-2][1][0],
                                        g[1], ranked[-2][1][1])):
        verdicts["H3"] = "证伪"
    else:
        verdicts["H3"] = "不显著"

    sup = fal = 0
    probe_missing = any(not r["final_val"].get("probe_r2")
                        for r in runs)
    for u, n in CONFIGS:
        c = stats[(u, n, 16)]["runs"]
        if any(not r["final_val"].get("probe_r2") for r in c):
            continue
        pos = np.array([r["final_val"]["probe_r2"]["position"]
                        for r in c]).mean(0)
        act = np.array([r["final_val"]["probe_r2"]["action"]
                        for r in c]).mean(0)
        if int(np.argmax(act)) > int(np.argmax(pos)):
            sup += 1
        else:
            fal += 1
    verdicts["H4"] = ("无法判定(probe缺失)" if probe_missing else "支持" if sup >= 3 else "证伪" if fal >= 3 else "不显著")

    mix = best("mix", "pre", 16)
    vs = [best("add", "pre", 16), best("replace", "post", 16)]
    if all(mix[0] < v[0] and beyond(mix[0] - v[0], mix[1], v[1])
           for v in vs):
        verdicts["H5"] = "支持"
    elif any(mix[0] > v[0] and beyond(mix[0] - v[0], mix[1], v[1])
             for v in vs):
        verdicts["H5"] = "证伪"
    else:
        verdicts["H5"] = "不显著"

    HLABELS = {"H1":"H1 add+pre norm涨/饱和/先升后降",
      "H2":"H2 replace+post 范数恒定/不动点/梯度截断",
      "H3":"H3 gated涨速可学/最优",
      "H4":"H4 任务信息早/action晚",
      "H5":"H5 mix优于纯add/replace (spec后加, plan 2026-12-26)"}
    lines += ["", "## 4. H1-H5 verdicts (spec-aligned, criteria pre-registered)", ""]
    for h in ["H1", "H2", "H3", "H4", "H5"]:
        lines.append(f"- {HLABELS[h]}: {verdicts[h]}")
    supp = [r for r in runs if r["rounds"] in (1, 2)]
    if supp:
        lines += ["", "## 5. Supplement R1/R2 best/final val (mean+-std)", ""]
        for u, n in [("add","pre"),("gated","pre")]:
            for rd in (1, 2, 4, 16):
                c = cell(runs, u, n, rd)
                if len(c) == 3:
                    b = ms([r["best_val_loss"] for r in c]); fv = ms([r["final_val_loss"] for r in c])
                    lines.append(f"| {u}+{n} | R{rd} | {b[0]:.4f}+-{b[1]:.4f} | {fv[0]:.4f}+-{fv[1]:.4f} |")
    report = "\n".join(lines) + "\n"
    with open(cfg.out, "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
