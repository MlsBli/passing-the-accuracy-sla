"""The gradient clip every method shares, and the CLFAIR_STEP_DIAG=1 audit of the step the
optimizer actually takes: cos(−Δθ, g_applied), and whether −Δθ still clears the safety margin and memory."""

import os

import numpy as np
import torch

_TINY = 1e-12


def _clip_flat_grad(g, max_norm):
    """g: [P] clipped to norm max_norm."""
    norm = g.norm()
    if norm > max_norm:
        g = g * (max_norm / (norm + 1e-8))
    return g


def _diag_sink_or_none():
    if os.environ.get("CLFAIR_STEP_DIAG") == "1":
        return {"cos_update": [], "safety_ok": [], "mem_ok": []}
    return None


def record_realized_step(sink: dict, d: torch.Tensor, g_applied: torch.Tensor, g_safety, g_mem, eps: float) -> None:
    """Append the three diagnostics for the realized step d: [P]."""
    dn, gn = d.norm() + _TINY, g_applied.norm() + _TINY
    sink["cos_update"].append(float((-d * g_applied).sum() / (dn * gn)))
    if g_safety is not None:
        g_sn = g_safety / (g_safety.norm() + 1e-8)
        sink["safety_ok"].append(float((-d * g_sn).sum() / dn) >= float(eps) / float(gn))
    if g_mem is not None:
        sink["mem_ok"].append(float((-d * g_mem).sum()) >= 0.0)


def _apply_step_with_diag(model, optimizer, g_applied, g_safety, g_mem, eps, sink):
    """optimizer.step(); the safety check rescales −Δθ to ‖g_applied‖ before testing the margin."""
    def _flat_params():
        return torch.cat([p.data.view(-1) for p in model.parameters()])
    theta0 = _flat_params().clone()
    optimizer.step()
    with torch.no_grad():
        record_realized_step(sink, _flat_params() - theta0, g_applied, g_safety, g_mem, eps)


def step_with_audit(model, optimizer, g_applied, g_safety, g_mem, eps, sink, n_steps):
    """optimizer.step(), auditing every fourth step under CLFAIR_STEP_DIAG=1."""
    if sink is not None and n_steps % 4 == 1:
        _apply_step_with_diag(model, optimizer, g_applied, g_safety, g_mem, eps, sink)
    else:
        optimizer.step()


def _mean_or(values, empty):
    return float(np.mean(values)) if values else empty


def _realized_stats(sink):
    if sink is None:
        return {}
    return {
        "realized_cos_update":  _mean_or(sink["cos_update"], float("nan")),
        "realized_safety_rate": _mean_or(sink["safety_ok"], float("nan")),
        "realized_mem_rate":    _mean_or(sink["mem_ok"], float("nan")),
        "n_diag_steps":         len(sink["cos_update"]),
    }
