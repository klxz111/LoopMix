"""Anti-collapse + v2 protocol tests. Run: python tests/test_v2.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from model.flow import LatentFlowV2, sinusoidal
from model.loop_block import LoopBlock
import measure

torch.manual_seed(0)
flow = LatentFlowV2(128, 2)
act = torch.randn(64, 2)

# 1. zero prediction loss is bounded away from zero
slot_in, target_v, t = flow.slot_input(act)
loss_zero = float(flow.loss(torch.zeros_like(target_v), target_v))
assert loss_zero > 0.1, loss_zero
print(f"PASS zero-pred loss {loss_zero:.4f} > 0.1 (no free lunch)")

# 2. no learnable parameter in target/readout path
assert not flow.W.requires_grad
learnable = [n for n, p in flow.named_parameters()]
assert all(n.startswith("time_mlp") for n in learnable), learnable
print(f"PASS only learnable params: {learnable}")

# 3. scaling readout path cannot change loss (readout not in loss)
before = float(flow.loss(slot_in, target_v))
with torch.no_grad():
    flow.W.mul_(0.0)
after = float(flow.loss(slot_in, target_v))
assert abs(before - after) < 1e-9
print("PASS zeroing W does not change loss (v1 hole closed)")

# 4. random target: training slot to fit noise does not reach ~0 quickly
flow2 = LatentFlowV2(128, 2)
block = LoopBlock(128, "mix", "pre")
opt = torch.optim.AdamW(list(block.parameters()) + list(flow2.parameters()), lr=1e-3)
for i in range(50):
    a = torch.randn(32, 2)  # fresh random action every step
    si, tv, _ = flow2.slot_input(a)
    h = torch.stack([torch.randn(32, 128), si], dim=1)
    mask = torch.zeros(32, 2, dtype=torch.bool); mask[:, -1] = True
    out, _ = block(h, 8, mask, return_trace=True)
    loss = flow2.loss(out[:, -1], tv)
    opt.zero_grad(); loss.backward(); opt.step()
assert float(loss) > 0.05, float(loss)
print(f"PASS random-target loss after 50 steps {float(loss):.4f} > 0.05")

# 5. t embedding varies with t
e1 = sinusoidal(torch.zeros(4, 1), 128); e2 = sinusoidal(torch.ones(4, 1), 128)
assert float((e1 - e2).abs().mean()) > 0.1
print("PASS t embedding discriminates t")

# 6. probe R2 timing shapes
trace = [torch.randn(64, 2, 128) for _ in range(5)]
pr = measure.probe_r2_timing(trace, {"position": torch.randn(64, 2)})
assert len(pr["position"]) == 5
print("PASS probe_r2_timing per-round")

# 7. readout inverts encode approximately
flow3 = LatentFlowV2(128, 2)
rec = flow3.readout(flow3.encode_action(act))
err = float(((rec - act) ** 2).mean())
assert err < 0.2, err
print(f"PASS fixed encode/readout roundtrip mse {err:.4f}")

print("ALL V2 TESTS PASS")
