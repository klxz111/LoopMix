"""Phase 0 anti-collapse tests. Run: python tests/test_phase0.py

Red-line assertions (fail = abort):
  * random-init RF loss is O(1)
  * std(v_star) ~= sqrt(2) for standardized a (a,eps indep unit var);
    std(a) == 1 by construction of standardization
  * grad wrt target == 0 / target carries no grad_fn
  * zeroing every learnable slot map leaves loss = E||v*||^2/d > 0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from model.loop_block import LoopBlock
from model.rectified_flow import RectifiedFlowSlot, sinusoidal

torch.manual_seed(0)
DIM, AD = 1024, 2
slot = RectifiedFlowSlot(DIM, AD)
block = LoopBlock(DIM, "mix", "pre", n_heads=8)

# standardized action: unit variance per dim by construction
a = torch.randn(4096, AD)
a = (a - a.mean(0)) / a.std(0)
x_t, v_star, t = slot.make_target(a)
print(f"std(a)={a.std():.3f} std(v_star)={v_star.std():.3f} "
      f"(expect ~1.414) mean(v_star)={v_star.mean():.3f}")
assert abs(float(a.std()) - 1.0) < 0.05
assert abs(float(v_star.std()) - 2 ** 0.5) < 0.1, float(v_star.std())
print("PASS target std: a unit, v*=a-eps sqrt(2)")

# target detached: no grad_fn, grad wrt target is exactly zero path
assert not v_star.requires_grad and v_star.grad_fn is None
a_req = a.clone().requires_grad_(True)
_, v2, _ = slot.make_target(a_req)
loss_probe = slot.loss(torch.randn(4096, DIM), v2)
loss_probe.backward()
assert a_req.grad is None or float(a_req.grad.abs().max()) == 0.0
print("PASS grad_target == 0 (target fully detached)")

# random-init loss O(1) through the full loop (mix+pre R=4)
torch.manual_seed(1)
a_b = torch.randn(64, AD)
x_t, v_star, t = slot.make_target(a_b)
h = torch.stack([torch.randn(64, DIM) * 0.1, slot.slot_token(x_t, t)], dim=1)
mask = torch.zeros(64, 2, dtype=torch.bool); mask[:, -1] = True
out, trace = block(h, 4, mask, return_trace=True)
loss0 = float(slot.loss(out[:, -1], v_star))
print(f"random-init loss {loss0:.4f}")
assert 0.1 < loss0 < 10.0, loss0
print("PASS random-init loss O(1)")

# zero every learnable slot map: loss must stay at E||v*||^2/AD ~ 2, not 0
with torch.no_grad():
    for p in slot.parameters():
        p.zero_()
h = torch.stack([torch.randn(64, DIM) * 0.1, slot.slot_token(x_t, t)], dim=1)
out, _ = block(h, 4, mask, return_trace=True)
loss_zeroed = float(slot.loss(out[:, -1], v_star))
floor = float((v_star ** 2).mean())
print(f"zeroed-slot loss {loss_zeroed:.4f} vs E||v*||^2/d {floor:.4f}")
# velocity readout zeroed -> pred exactly 0 -> loss == floor exactly
assert abs(loss_zeroed - floor) < 1e-5 and loss_zeroed > 0.5
print("PASS collapse impossible: zeroing learnables gives loss floor > 0")

# t embedding discriminates t
e1 = sinusoidal(torch.zeros(4, 1), DIM)
e2 = sinusoidal(torch.ones(4, 1), DIM)
assert float((e1 - e2).abs().mean()) > 0.05
print("PASS t embedding discriminates t")

# fresh random actions each step: cannot memorize to ~0
torch.manual_seed(2)
slot2 = RectifiedFlowSlot(256, AD)
block2 = LoopBlock(256, "mix", "pre", n_heads=4)
opt = torch.optim.AdamW(list(block2.parameters()) + list(slot2.parameters()),
                        lr=1e-3)
for i in range(60):
    a_i = torch.randn(32, AD)  # fresh target every step
    x_t, v_star, t = slot2.make_target(a_i)
    h = torch.stack([torch.randn(32, 256) * 0.1, slot2.slot_token(x_t, t)],
                    dim=1)
    m = torch.zeros(32, 2, dtype=torch.bool); m[:, -1] = True
    out, _ = block2(h, 4, m, return_trace=True)
    loss = slot2.loss(out[:, -1], v_star)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"random-target loss after 60 steps {float(loss):.4f} (floor ~2)")
assert float(loss) > 0.5, float(loss)
print("PASS random-target loss stays O(1)")

# dyn regularizer default off in train_phase0 CLI
import subprocess
help_out = subprocess.run(
    [sys.executable, "train_phase0.py", "--help"], capture_output=True,
    text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
assert "--dyn-weight" in help_out.stdout
src = open(os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "train_phase0.py")).read()
assert 'default=0.0' in src and "dyn-weight" in src
print("PASS dyn-weight default 0.0 in train_phase0")

print("ALL PHASE0 TESTS PASS")
