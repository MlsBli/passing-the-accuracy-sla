"""FAIR-GEM parts both suites share: group losses, the margin and cyclic projections, and the projection log."""

import numpy as np
import torch

from clea.steps import _mean_or, _realized_stats


def _mode_or_nan(values):
    if not values:
        return float("nan")
    vals, counts = np.unique(values, return_counts=True)
    return int(vals[np.argmax(counts)])


def _switch_rate(values):
    if len(values) < 2:
        return 0.0
    return float(np.mean(np.asarray(values[1:]) != np.asarray(values[:-1])))


def _diag_stats(loss_gaps, worst_groups, best_groups):
    gaps = loss_gaps or [0.0]
    q = np.percentile(gaps, [10, 50, 90])
    return {
        "loss_gap_mean": float(np.mean(gaps)),
        "loss_gap_std": float(np.std(gaps)),
        "loss_gap_p10": float(q[0]),
        "loss_gap_p50": float(q[1]),
        "loss_gap_p90": float(q[2]),
        "worst_group_mode": _mode_or_nan(worst_groups),
        "best_group_mode": _mode_or_nan(best_groups),
        "worst_group_switch_rate": _switch_rate(worst_groups),
        "best_group_switch_rate": _switch_rate(best_groups),
    }


def unit(v):
    """v / ‖v‖, so the margin eps is scale-invariant."""
    return v / (v.norm() + 1e-8)


def project_margin(g, u, eps):
    """g̃ = g − (gᵀu − eps)·u when gᵀu < eps, for unit safety direction u: [P]; eps = 0 only forbids
    increasing disparity, eps > 0 forces a decrease."""
    dot = (g * u).sum()
    if dot < eps:
        g = g - (dot - eps) * u
    return g


def group_mean_losses(per_sample, sb):
    """{group: mean loss} over groups with at least two samples in the batch; per_sample, sb: [B]."""
    losses = {}
    for g in sb.unique():
        mask = sb == g
        if mask.sum() >= 2:
            losses[g.item()] = per_sample[mask].mean()
    return losses


def group_losses_no_grad(forward, criterion, xb, yb, sb):
    """{group: mean loss as a float}, one no-grad forward per group with at least two samples; forward
    maps inputs to logits."""
    with torch.no_grad():
        return {int(g.item()): criterion(forward(xb[sb == g]), yb[sb == g]).mean().item()
                for g in sb.unique() if (sb == g).sum() >= 2}


def project_dual(g, g_mem, g_safety, eps, iters, project_mem):
    """iters cyclic projections of g: [P] onto {gᵀg_mem ≥ 0} (project_mem) and {gᵀû_safety ≥ eps};
    no Dykstra correction, so not the nearest feasible point."""
    g = g.clone()
    u = unit(g_safety) if g_safety is not None else None
    for _ in range(iters):
        if g_mem is not None:
            g = project_mem(g, g_mem)
        if u is not None:
            g = project_margin(g, u, eps)
    return g


class ProjectionLog:
    """Per-task projection counts and group diagnostics, reported as a method's proj_stats."""

    def __init__(self, memory):
        self.memory = memory  # False for Fair-DER++, which has no memory projection
        self.n_steps = self.n_safety_proj = self.n_mem_proj = 0
        self.dro_losses, self.eps_vals, self.dot_safety = [], [], []
        self.loss_gaps, self.worst_groups, self.best_groups = [], [], []

    def record(self, diag, dro_loss, eps, g, g_safety, g_mem):
        """g, g_safety, g_mem: [P], with g the task gradient before clipping or projection."""
        if diag is not None:
            self.loss_gaps.append(diag["loss_gap"])
        if diag is not None and "worst_group" in diag:
            self.worst_groups.append(diag["worst_group"])
            self.best_groups.append(diag["best_group"])
        self.n_steps += 1
        self.dro_losses.append(dro_loss)
        self.eps_vals.append(eps)
        if g_safety is not None:
            dot = float((g * unit(g_safety)).sum().item())
            self.dot_safety.append(dot)
            self.n_safety_proj += dot < eps
        if g_mem is not None:
            self.n_mem_proj += float((g * g_mem).sum().item()) < 0

    def stats(self, sink):
        n = self.n_steps
        out = {"safety_proj_rate": self.n_safety_proj / n if n else 0.0}
        if self.memory:
            out["mem_proj_rate"] = self.n_mem_proj / n if n else 0.0
        out.update({"mean_dro_loss": _mean_or(self.dro_losses, 0.0),
                    "mean_eps_t": _mean_or(self.eps_vals, 0.0),
                    "mean_dot_safety": _mean_or(self.dot_safety, 0.0),
                    "n_steps": n})
        out.update(_diag_stats(self.loss_gaps, self.worst_groups, self.best_groups))
        out.update(_realized_stats(sink))
        return out
