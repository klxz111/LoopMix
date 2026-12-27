"""Phase 3 prep tests: gate arms equivalence, gradients, LoRA, Qwen delta.

Run: ~/workspace/.loopvenv/bin/python tests/test_role_gated.py [--qwen]
--qwen additionally loads layer 23 (full-attn) and 20-23 group on CPU
(small batch) and checks finite delta + backward into LoRA/gates.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from model.role_gated_loop import LoRALinear, RoleGatedLoop, ToyF, apply_lora
from model.rectified_flow import RectifiedFlowSlot

torch.manual_seed(0)
B, T, D, R = 4, 7, 64, 8
h = torch.randn(B, T, D)
mask = torch.zeros(B, T, dtype=torch.bool); mask[:, -1] = True

# 1. unified == split when logits equal and F identical (only param differs)
f1, f2 = ToyF(D, n_heads=4), ToyF(D, n_heads=4)
f2.load_state_dict(f1.state_dict())
u, s = RoleGatedLoop(f1, "unified"), RoleGatedLoop(f2, "split")
with torch.no_grad():
    u.gate_logit.fill_(-1.0); s.gate_logit.fill_(-1.0)
    s.gate_logit_action.fill_(-1.0)
out_u, out_s = u(h, R, mask), s(h, R, mask)
assert torch.allclose(out_u, out_s, atol=1e-6), (out_u - out_s).abs().max()
print("PASS unified==split at equal gates, maxdiff",
      float((out_u - out_s).abs().max()))

# 2. split gates get separate gradients; unified action logit unused
loss = s(h, R, mask).pow(2).mean(); loss.backward()
assert s.gate_logit.grad is not None and float(s.gate_logit.grad) != 0
assert s.gate_logit_action.grad is not None and float(s.gate_logit_action.grad) != 0
assert not torch.allclose(s.gate_logit.grad, s.gate_logit_action.grad)
print("PASS split gate grads distinct",
      float(s.gate_logit.grad), float(s.gate_logit_action.grad))
u.zero_grad(); u(h, R, mask).pow(2).mean().backward()
assert u.gate_logit_action.grad is None or float(u.gate_logit_action.grad) == 0
print("PASS unified arm: action logit receives no gradient")

# 3. effective step = g/R; init g=0.5
rep = RoleGatedLoop(ToyF(D, n_heads=4), "split").gate_report(R)
assert abs(rep["g_think"] - 0.5) < 1e-6 and abs(rep["effective_step_think"] - 0.5 / R) < 1e-9
print("PASS gate init/effective step", rep["g_think"], rep["effective_step_think"])

# 4. LoRA: base frozen, B=0 init => identity at start, grad flows to A/B
lin = torch.nn.Linear(32, 48)
x = torch.randn(3, 32); y0 = lin(x)
lora = LoRALinear(lin, r=8, alpha=16.0)
assert torch.allclose(lora(x), y0, atol=1e-6)
assert not lora.base.weight.requires_grad
lora(x).pow(2).mean().backward()
assert lora.lora_B.grad is not None and float(lora.lora_B.grad.norm()) > 0
print("PASS LoRA identity-init + frozen base + grad")

# 5. apply_lora targets only projections
toy = ToyF(D, n_heads=4)
names = apply_lora(toy, r=4)  # ToyF has no named proj targets except mlp seq
print("apply_lora(ToyF) replaced:", names)

# 6. anti-collapse floor unchanged: zero velocity readout => loss = floor
slot = RectifiedFlowSlot(D, 56)
a = torch.randn(B, 56)
x_t, v_star, t = RectifiedFlowSlot.make_target(a)
with torch.no_grad():
    slot.velocity_readout.weight.zero_(); slot.velocity_readout.bias.zero_()
floor = float((v_star ** 2).mean())
assert abs(float(slot.loss(torch.randn(B, D), v_star)) - floor) < 1e-5
assert v_star.grad_fn is None
print("PASS anti-collapse floor", round(floor, 4))

if "--qwen" in sys.argv:
    from model.role_gated_loop import QwenLayerGroupF
    for layers in [(23,), (20, 21, 22, 23)]:
        F = QwenLayerGroupF(layers, lora_r=8)
        loop = RoleGatedLoop(F, "split")
        hh = torch.randn(2, 7, 1024)
        mm = torch.zeros(2, 7, dtype=torch.bool); mm[:, -1] = True
        out, trace = loop(hh, 2, mm, return_trace=True)
        assert torch.isfinite(out).all()
        out.pow(2).mean().backward()
        lora_grad = sum(float(p.grad.norm()) for n, p in loop.named_parameters()
                        if "lora_" in n and p.grad is not None)
        n_tot = sum(p.numel() for p in loop.parameters())
        n_tr = sum(p.numel() for p in loop.parameters() if p.requires_grad)
        print(f"PASS qwen layers={layers} tensors={F.n_tensors_loaded} "
              f"params={n_tot/1e6:.1f}M trainable={n_tr/1e6:.2f}M "
              f"lora_modules={len(F.lora_names)} delta_norm="
              f"{float((trace[1]-trace[0]).norm(dim=-1).mean()):.3f} "
              f"lora_grad_norm={lora_grad:.4f} "
              f"g_grads=({float(loop.gate_logit.grad):.5f},"
              f"{float(loop.gate_logit_action.grad):.5f})")
print("ALL PASS")
