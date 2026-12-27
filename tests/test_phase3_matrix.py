"""Phase3 formal matrix tests (CPU). Run:
~/workspace/.loopvenv/bin/python tests/test_phase3_matrix.py
Covers: interleaved order, fixed config in every command (DDP
micro64x2=global128, ck=all, eval 2048/500, scaler 64), gate only
on first run at step 200, finite_gate_pass verdict table.
DDP/NCCL itself cannot be verified locally (no CUDA)."""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_phase3 import finite_gate_pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "phase3_matrix", os.path.join(ROOT, "kaggle/phase3_matrix.py"))
mx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mx)


def test_order_interleaved():
    assert mx.ORDER == [("split", 0), ("unified", 0), ("split", 1),
                        ("unified", 1), ("split", 2), ("unified", 2)]
    print("PASS order split/unified interleaved s0,s1,s2")


def test_fixed_config_commands():
    for i, (mode, seed) in enumerate(mx.ORDER):
        cmd = mx.train_cmd(mode, seed, 2000, "/tmp/out",
                           gate_step=200 if i == 0 else 0)
        s = " ".join(cmd)
        for frag in ["--nproc_per_node=2", "--batch 64", "--accum 1",
                     "--grad-checkpoint-mode all", "--steps 2000",
                     "--rounds 8", "--val-every 500",
                     "--eval-max-val 2048", "--scaler-init-scale 64",
                     f"--gate-mode {mode}", f"--seed {seed}"]:
            assert frag in s, (frag, s)
        gate = cmd[cmd.index("--gate-check-step") + 1]
        assert gate == ("200" if i == 0 else "0"), (i, gate)
    print("PASS fixed config all 6 cmds; gate200 first run only")


def test_gate_verdict_table():
    assert finite_gate_pass(0, 0, True, 0)
    assert finite_gate_pass(0, 0, True, 2)
    assert not finite_gate_pass(0, 0, True, 3)    # skipped over
    assert not finite_gate_pass(1, 0, True, 0)    # loss nf
    assert not finite_gate_pass(0, 1, True, 0)    # unmanaged
    assert not finite_gate_pass(0, 0, False, 0)   # params nf
    # old smoke counts (skipped 7/8/9) still fail
    for sk in (7, 8, 9):
        assert not finite_gate_pass(0, 0, True, sk)
    print("PASS gate verdict table incl old smoke still FAIL")


def test_shuffle_cmd():
    cmd = mx.train_cmd("unified", 0, 200, "/tmp/out", shuffle=True,
                       val_every=100)
    s = " ".join(cmd)
    assert "--shuffle-lang" in s and "--steps 200" in s
    assert "--gate-check-step 0" in s
    print("PASS shuffle-last cmd 200 steps, no gate")


if __name__ == "__main__":
    test_order_interleaved()
    test_fixed_config_commands()
    test_gate_verdict_table()
    test_shuffle_cmd()
    print("ALL PASS")
