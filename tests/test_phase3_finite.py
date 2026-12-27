"""Phase 3 finite-fix tests (CPU). Run:
~/workspace/.loopvenv/bin/python tests/test_phase3_finite.py
Covers: optimizer_step finite guard (clip never sees inf grads,
nonfinite step skipped with params untouched, scheduler only on real
steps), smoke finite_check pre-registered verdict incl. old smoke
numbers still failing, scaler defaults in train_phase3 args.
GPU/fp16 overflow itself cannot be reproduced locally (no CUDA)."""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from train_phase3 import optimizer_step

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "phase3_smoke", os.path.join(ROOT, "kaggle/phase3_smoke.py"))
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def make(grad):
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    p.grad = grad.clone()
    opt = torch.optim.SGD([p], lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return p, opt, sched, scaler


def test_finite_step_clips_and_steps():
    p, opt, sched, scaler = make(torch.tensor([3.0, 4.0, 0.0]))  # gn=5
    st = optimizer_step(opt, sched, scaler, [[p]], grad_clip=1.0)
    assert abs(st["gn"] - 5.0) < 1e-6 and not st["skipped"]
    # clipped grad = [0.6,0.8,0], lr 0.1 -> params move by 0.06/0.08
    assert torch.allclose(p.detach(), torch.tensor([0.94, 1.92, 3.0]),
                          atol=1e-6), p
    assert sched.last_epoch == 1
    print("PASS finite step: gn=5 clipped to 1.0, stepped, sched advanced")


def test_inf_grad_skipped_no_nan_no_param_write():
    p, opt, sched, scaler = make(
        torch.tensor([float("inf"), 1.0, 2.0]))
    st = optimizer_step(opt, sched, scaler, [[p]], grad_clip=1.0)
    assert st["skipped"] and not torch.isfinite(torch.tensor(st["gn"]))
    # params untouched, scheduler not advanced
    assert torch.equal(p.detach(), torch.tensor([1.0, 2.0, 3.0]))
    assert sched.last_epoch == 0
    # clip must not have turned inf grad into NaN (old code did: inf*0)
    assert torch.isinf(p.grad[0]) and not torch.isnan(p.grad).any(), p.grad
    print("PASS inf grad: step skipped, params untouched, no NaN written, "
          "sched held")


def test_nan_grad_skipped():
    p, opt, sched, scaler = make(
        torch.tensor([float("nan"), 1.0, 2.0]))
    st = optimizer_step(opt, sched, scaler, [[p]], grad_clip=1.0)
    assert st["skipped"]
    assert torch.equal(p.detach(), torch.tensor([1.0, 2.0, 3.0]))
    assert sched.last_epoch == 0
    print("PASS nan grad: step skipped, params untouched")


def run_dict(loss_nf=0, managed=0, unmanaged=0, skipped=0,
             params_finite=True):
    return {"loss_nonfinite_steps": loss_nf,
            "grad_nonfinite_managed_steps": managed,
            "grad_nonfinite_unmanaged_steps": unmanaged,
            "skipped_steps": skipped, "params_finite": params_finite}


def test_finite_check_verdict():
    assert smoke.finite_check(run_dict()) is True
    assert smoke.finite_check(run_dict(managed=2, skipped=2)) is True
    # old smoke runs (grad_nf=overflow=7/8/9, all managed) still FAIL:
    for n in (7, 8, 9):
        assert smoke.finite_check(
            run_dict(managed=n, skipped=n)) is False, n
    assert smoke.finite_check(run_dict(managed=3, skipped=3)) is False
    assert smoke.finite_check(
        run_dict(unmanaged=1, skipped=0)) is False
    assert smoke.finite_check(run_dict(loss_nf=1)) is False
    assert smoke.finite_check(run_dict(params_finite=False)) is False
    assert smoke.finite_check({}) is False  # old result.json fails closed
    print("PASS finite_check: 0-2 managed skips pass; old 7/8/9 fail; "
          "loss/unmanaged/params hard-fail; missing fields fail closed")


def test_scaler_defaults():
    src = open(os.path.join(ROOT, "train_phase3.py")).read()
    assert '"--scaler-init-scale", type=float, default=64.0' in src
    assert "init_scale=cfg.scaler_init_scale" in src
    assert "growth_interval=cfg.scaler_growth_interval" in src
    # architecture semantics untouched
    assert '"--rounds", type=int, default=8' in src
    assert '"--grad-clip", type=float, default=1.0' in src
    print("PASS scaler defaults: init_scale=64 wired, growth pinned, "
          "rounds/clip unchanged")


if __name__ == "__main__":
    test_finite_step_clips_and_steps()
    test_inf_grad_skipped_no_nan_no_param_write()
    test_nan_grad_skipped()
    test_finite_check_verdict()
    test_scaler_defaults()
    print("ALL PASS")
