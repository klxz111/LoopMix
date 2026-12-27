"""Numeric unit tests: 4 updates x 3 norms norm evolution + flow overfit.

Run: python3 tests/test_loop_block.py   (CPU, small dims)
Expected directions (plan H1-H3/H5):
  add+pre: residual norm grows with rounds
  replace+post: norm pinned near LN scale (constant magnitude)
  gated: growth slower than add (gate init sigmoid(0)=0.5)
  mix-alpha: norm between add and replace magnitudes
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from model.loop_block import LoopBlock, LatentFlowAction, UPDATES, NORMS
import measure

torch.manual_seed(0)
B, T, D = 8, 12, 32
h0 = torch.randn(B, T, D)
mask = torch.zeros(B, T, dtype=torch.bool); mask[:, -1] = True

results = {}
for upd in UPDATES:
    for nrm in NORMS:
        torch.manual_seed(0)
        blk = LoopBlock(D, upd, nrm)
        with torch.no_grad():
            _, trace = blk(h0, 16, mask, return_trace=True)
        norms = measure.residual_norms(trace)
        results[(upd, nrm)] = norms
        print(f"{upd:8s} {nrm:6s} norm r0={norms[0]:.2f} r4={norms[4]:.2f} "
              f"r16={norms[-1]:.2f} class={measure.dynamics_class(trace)}")

checks = []
def chk(name, cond):
    checks.append(cond); print(("PASS " if cond else "FAIL ") + name)

chk("add+pre norm grows", results[("add", "pre")][-1] > results[("add", "pre")][0] * 1.5)
chk("replace+post norm pinned", results[("replace", "post")][-1] < results[("replace", "post")][0] * 2)
chk("gated grows slower than add (pre)",
    results[("gated", "pre")][-1] < results[("add", "pre")][-1])
chk("mix between add and replace (pre)",
    results[("replace", "pre")][-1] * 0.5 < results[("mix", "pre")][-1]
    < results[("add", "pre")][-1] * 1.5)
chk("post norm bounds add growth",
    results[("add", "post")][-1] < results[("add", "pre")][-1])

# position-mix variant runs and differs from alpha-mix
torch.manual_seed(0)
blk = LoopBlock(D, "mix", "pre", mix_mode="position")
with torch.no_grad():
    out, trace = blk(h0, 4, mask, return_trace=True)
chk("position-mix runs, finite", bool(torch.isfinite(out).all()))

# flow matching overfit: loss decreases on a fixed small batch
torch.manual_seed(0)
blk = LoopBlock(D, "gated", "pre")
flow = LatentFlowAction(D, 4)
opt = torch.optim.AdamW(list(blk.parameters()) + list(flow.parameters()), lr=3e-3)
action = torch.randn(B, 4)
losses = []
for i in range(60):
    out = blk(h0, 4, mask)
    loss = flow.loss(out[:, -1], action)
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(float(loss))
print(f"flow loss first5={sum(losses[:5])/5:.4f} last5={sum(losses[-5:])/5:.4f}")
chk("flow loss decreases", sum(losses[-5:]) < sum(losses[:5]))

# anytime readout shapes
outs = flow.sample(blk, h0, 4, mask)
chk("anytime readouts per round", len(outs) == 4 and outs[0].shape == (B, 4))

print(f"\n{sum(checks)}/{len(checks)} PASS")
sys.exit(0 if all(checks) else 1)
