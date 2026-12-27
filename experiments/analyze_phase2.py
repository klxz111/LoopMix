"""Phase 2 report: best/final velocity MSE mean+-std, R-gap verdicts.

Pre-registered criteria: an R effect counts only if |mean diff| >
pooled seed std AND > 0.02 velocity MSE (Phase 1 seed std ~0.005-0.03
on PushT; Bridge noisier, 0.02 floor avoids over-reading). Mixed
code_hash across runs => report refuses verdicts (Phase 1 lesson).
"""
import argparse
import glob
import json
import os
import statistics as st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/phase2_report.md")
    cfg = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(cfg.runs, "phase2-*/result.json"))):
        with open(f) as fh:
            d = json.load(fh)
        c = d["config"]
        rows.append({"config": f"{c['update']}+{c['norm']}", "R": c["rounds"],
                     "seed": c["seed"], "best": d["best_val_loss"],
                     "final": d["final_val_loss"],
                     "floor": d["zero_velocity_floor"],
                     "dyn": d["dynamics_class"],
                     "code_hash": d["code_hash"],
                     "anytime_a": d["final_val"]["anytime_action_mse"],
                     "probe": d["final_val"]["probe_r2"]})
    assert rows, "no phase2 runs found"
    hashes = {r["code_hash"] for r in rows}
    lines = [f"# Phase 2 report ({len(rows)} runs)", "",
             "Metric: best/final = Rectified Flow velocity MSE "
             "(standardized 8x7 chunk), floor ~2.0. "
             f"code_hashes: {sorted(hashes)}", "",
             "| config | R | best mean+-std | final mean+-std | dyn |",
             "|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault((r["config"], r["R"]), []).append(r)
    for (conf, R) in sorted(groups):
        g = groups[(conf, R)]
        lines.append(
            f"| {conf} | {R} | {st.mean(x['best'] for x in g):.4f}+-"
            f"{st.pstdev([x['best'] for x in g]):.4f} | "
            f"{st.mean(x['final'] for x in g):.4f}+-"
            f"{st.pstdev([x['final'] for x in g]):.4f} | "
            f"{','.join(x['dyn'] for x in g)} |")
    lines += ["", "## R-gap verdicts (pre-registered: |diff|>pooled std and >0.02)"]
    if len(hashes) > 1:
        lines.append("REFUSED: mixed code_hash across runs; re-run or split.")
    else:
        for conf in sorted({c for c, _ in groups}):
            for r1, r2 in [(2, 4), (4, 16), (2, 16)]:
                if (conf, r1) not in groups or (conf, r2) not in groups:
                    continue
                a = [x["best"] for x in groups[(conf, r1)]]
                b = [x["best"] for x in groups[(conf, r2)]]
                diff = st.mean(b) - st.mean(a)
                pooled = (st.pstdev(a) ** 2 + st.pstdev(b) ** 2) ** 0.5
                verdict = ("significant" if abs(diff) > pooled
                           and abs(diff) > 0.02 else "not significant")
                lines.append(f"- {conf} R{r2} vs R{r1}: diff {diff:+.4f} "
                             f"pooled_std {pooled:.4f} -> {verdict}")
    with open(cfg.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
