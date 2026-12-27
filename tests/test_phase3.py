"""Phase 3 revised tests. Run: python tests/test_phase3.py [--qwen]
Default: logic tests with tiny random layers? Qwen load is ~15-50s CPU;
--qwen runs real middle-layer forward/backward + rel-update check.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from train_phase3 import SpecialTokens, load_languages


def test_special_token_scale():
    torch.manual_seed(0)
    sp = SpecialTokens()
    obs = torch.randn(4, 1024)  # per-dim standardized
    st = torch.randn(4, 7)
    vis = sp.vis_token(obs, st)
    reg = sp.register_tokens(4)
    act = sp.action_token(torch.randn(4, 56), torch.rand(4, 1))
    for name, tok in [("vis", vis), ("register", reg[:, 0]),
                      ("action", act)]:
        n = float(tok.norm(dim=-1).mean())
        assert 0.3 < n < 1.2, f"{name} norm {n} not embed scale (~0.63)"
        print(f"PASS {name} token norm {n:.3f} (embed scale, not 32)")


def test_unified_gate_in_graph_for_ddp():
    """Regression 2026-12-27: unified DDP crashed 'mark a variable
    ready only once' because find_unused_parameters=True (unified
    only, gate_logit_action unused) + velocity/readout params used
    outside DDP forward. Fix: 0-coefficient gate_logit_action term
    + find_unused=False both arms. Assert value/grad semantics and
    that the trainer never re-enables find_unused."""
    import torch.nn as nn
    from model.phase3_core import PreludeLoopCoda
    m = object.__new__(PreludeLoopCoda)
    nn.Module.__init__(m)
    m.gate_mode = "unified"
    m.gate_logit = nn.Parameter(torch.tensor([0.3]))
    m.gate_logit_action = nn.Parameter(torch.tensor([-0.7]))
    g = m.gates()
    assert float(g["g_action"]) == float(g["g_context"]), g
    (g["g_context"] + 2 * g["g_action"]).backward()
    assert m.gate_logit_action.grad is not None
    assert float(m.gate_logit_action.grad) == 0.0
    assert float(m.gate_logit.grad) > 0
    src = open(os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))),
        "train_phase3.py")).read()
    assert "find_unused_parameters=False" in src
    assert "find_unused_parameters=True" not in src
    assert 'find_unused_parameters=(cfg.gate_mode' not in src
    print("PASS unified gate in graph (0-coef), find_unused=False")


def test_languages_from_parts():
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache = os.path.join(root, "data/cache/bridge_probe")
    manifest = json.load(open(os.path.join(cache, "bridge_manifest.json")))
    langs, src = load_languages(cache, manifest)
    assert len(langs) == manifest["episodes"] == 35
    assert all(isinstance(x, str) and x for x in langs)
    print(f"PASS languages from {src}: {len(langs)} texts, e.g. {langs[0]!r}")


def test_qwen_middle_core():
    from model.phase3_core import PreludeLoopCoda, CORE_LAYERS
    assert CORE_LAYERS == (12, 13, 14, 15)
    outs = {}
    for mode in ("unified", "split"):
        torch.manual_seed(0)
        m = PreludeLoopCoda(gate_mode=mode, dtype_frozen=torch.bfloat16)
        counts = m.param_counts()
        assert counts["core"] > 80e6 and counts["trainable"] > 80e6
        assert not any(p.requires_grad for p in m.prelude.parameters())
        assert not any(p.requires_grad for p in m.embed.parameters())
        assert not any(p.requires_grad for p in m.coda.parameters())
        B, T = 2, 14  # lang 8 + vis + register4 + action
        torch.manual_seed(1)
        h = torch.randn(B, T, 1024) * 0.02
        mask = torch.ones(B, T, dtype=torch.long)
        amask = torch.zeros(B, T, dtype=torch.bool); amask[:, -1] = True
        y, info = m(h, mask, amask, rounds=8)
        assert torch.isfinite(y).all()
        rel = info["rel_updates"]
        assert len(rel) == 8 and all(0.005 < r < 0.5 for r in rel), rel
        loss = y[:, -1].pow(2).mean()
        loss.backward()
        gcore = [p.grad for p in m.core.parameters() if p.grad is not None]
        assert gcore and all(torch.isfinite(g).all() for g in gcore)
        assert m.gate_logit.grad is not None
        outs[mode] = y.detach()
        print(f"PASS qwen {mode}: core {counts['core']/1e6:.1f}M trainable, "
              f"rel_updates {[round(r,4) for r in rel]}")
        del m
    # equal gates at init (g=0.5 both) -> arms identical forward
    diff = float((outs["unified"] - outs["split"]).abs().max())
    assert diff < 1e-4, f"arm equivalence diff {diff}"
    print(f"PASS arm equivalence at equal gates maxdiff {diff:.2e}")


def test_checkpoint_and_chunk_equivalence():
    """OOM fix must not change semantics: grad checkpointing on/off and
    linear chunk 16 vs 64 give same output and core gradients."""
    from model.phase3_core import PreludeLoopCoda
    outs, grads = {}, {}
    for tag, kw in [("ckpt+chunk16", dict(grad_checkpoint=True,
                                          linear_chunk=16)),
                    ("nockpt+chunk64", dict(grad_checkpoint=False,
                                            linear_chunk=64))]:
        torch.manual_seed(0)
        m = PreludeLoopCoda(gate_mode="split",
                            dtype_frozen=torch.bfloat16, **kw)
        B, T = 2, 14
        torch.manual_seed(1)
        h = (torch.randn(B, T, 1024) * 0.02).requires_grad_(True)
        mask = torch.ones(B, T, dtype=torch.long)
        amask = torch.zeros(B, T, dtype=torch.bool); amask[:, -1] = True
        y, _ = m(h, mask, amask, rounds=2)
        loss = y[:, -1].pow(2).mean()
        loss.backward()
        outs[tag] = y.detach()
        grads[tag] = (float(m.gate_logit.grad),
                      float(m.gate_logit_action.grad),
                      float(h.grad.norm()))
        # frozen params carry no grad; optimizer scope = core+special
        assert all(p.grad is None for p in m.prelude.parameters())
        assert all(p.grad is None for p in m.coda.parameters())
        assert all(p.grad is None for p in m.embed.parameters())
        print(f"PASS {tag}: loss {float(loss):.6f} grads {grads[tag]}")
        del m
    diff = float((outs["ckpt+chunk16"] - outs["nockpt+chunk64"]).abs().max())
    assert diff < 1e-3, f"checkpoint/chunk output diff {diff}"
    # grad tol 2%: chunk16-vs-64 is exact in fp32 (maxdiff 0 measured
    # on the rule directly) but bf16 frozen stages amplify the tiny
    # reassociation diff through 20 layers of backward (~0.9% seen).
    for a, b in zip(grads["ckpt+chunk16"], grads["nockpt+chunk64"]):
        assert abs(a - b) < 0.02 * max(1.0, abs(b)), (a, b)
    print(f"PASS checkpoint+chunk16 equivalence maxdiff {diff:.2e}")


if __name__ == "__main__":
    test_special_token_scale()
    test_unified_gate_in_graph_for_ddp()
    test_languages_from_parts()
    if "--qwen" in sys.argv:
        test_qwen_middle_core()
        test_checkpoint_and_chunk_equivalence()
    print("ALL PASS")
