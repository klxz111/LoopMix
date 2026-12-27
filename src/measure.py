"""Measurement protocol (plan §6, fixed in advance).

1. success/coverage vs rounds   2. residual & grad norm vs rounds
3. adjacent-round cosine/norm-ratio (flow vs attractor)
4. linear-probe information timing (task/position/action)
5. anytime decode accuracy vs rounds
"""
from __future__ import annotations

import torch
import torch.nn.functional as TF


def residual_norms(trace: list[torch.Tensor]) -> list[float]:
    return [float(h.norm(dim=-1).mean()) for h in trace]


def adjacent_cosine(trace: list[torch.Tensor]) -> list[float]:
    return [float(TF.cosine_similarity(trace[i].flatten(1), trace[i + 1].flatten(1), dim=1).mean())
            for i in range(len(trace) - 1)]


def norm_ratios(trace: list[torch.Tensor]) -> list[float]:
    n = residual_norms(trace)
    return [n[i + 1] / max(n[i], 1e-9) for i in range(len(n) - 1)]


def grad_norm(model: torch.nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.norm()) ** 2
    return total ** 0.5


def linear_probe_accuracy(features: torch.Tensor, labels: torch.Tensor,
                          steps: int = 200, lr: float = 0.05) -> float:
    """Train a linear probe on frozen features; return train accuracy.

    For timing curves the same protocol is applied per round; probe
    capacity/protocol fixed so curves are comparable across rounds.
    """
    x = features.detach().float()
    y = labels.detach().long()
    clf = torch.nn.Linear(x.shape[1], int(y.max()) + 1)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = TF.cross_entropy(clf(x), y)
        loss.backward(); opt.step()
    with torch.no_grad():
        return float((clf(x).argmax(1) == y).float().mean())


def probe_timing(trace: list[torch.Tensor], labels: dict[str, torch.Tensor],
                 pool: str = "mean") -> dict[str, list[float]]:
    """labels: name -> [B] class ids. Returns name -> accuracy per round."""
    out = {}
    for name, y in labels.items():
        accs = []
        for h in trace:
            feats = h.mean(1) if pool == "mean" else h[:, 0]
            accs.append(linear_probe_accuracy(feats, y))
        out[name] = accs
    return out


def anytime_errors(readouts: list[torch.Tensor], target: torch.Tensor) -> list[float]:
    return [float(TF.mse_loss(r, target)) for r in readouts]


def dynamics_class(trace: list[torch.Tensor]) -> str:
    """Heuristic label for the phase diagram cell."""
    n = residual_norms(trace)
    cos = adjacent_cosine(trace)
    if n[-1] > 3 * max(n[0], 1e-9):
        return "growing/saturating"
    if cos and cos[-1] > 0.99:
        return "attractor"
    return "flow"


def linear_probe_r2(features: torch.Tensor, targets: torch.Tensor,
                    ridge: float = 1.0) -> float:
    """Closed-form ridge probe; R2 on same set (fixed protocol per round)."""
    x = features.detach().float()
    y = targets.detach().float()
    if y.dim() == 1:
        y = y.unsqueeze(1)
    x = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)
    A = x.T @ x + ridge * torch.eye(x.shape[1])
    W = torch.linalg.solve(A, x.T @ y)
    pred = x @ W
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean(0)) ** 2).sum().clamp(min=1e-9)
    return float(1 - ss_res / ss_tot)


def probe_r2_timing(trace, targets: dict) -> dict:
    """targets: name -> [B,D] continuous. Returns name -> R2 per round."""
    return {name: [linear_probe_r2(h.mean(1), y) for h in trace]
            for name, y in targets.items()}
