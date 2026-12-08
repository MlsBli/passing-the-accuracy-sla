"""Post-Adam ablation: θ ← θ₀ − Π(−Δθ), Π the projection onto {u : ⟨u, ĝ_s⟩ ≥ κ‖u‖}, κ = ε / ‖g_applied‖,
alternated for FAIR-GEM with the memory half-space; weight decay is projected too, optimizer moments are not."""
from __future__ import annotations

import torch

from clea.steps import record_realized_step

_TINY = 1e-12
# Margin: aim inside the cone so float32 rounding cannot leave a step just outside it.
_MARGIN = 1e-4


def project_cone(v: torch.Tensor, axis: torch.Tensor, kappa: float) -> torch.Tensor:
    """Nearest point to v: [P] in {u : ⟨u, â⟩ ≥ kappa·‖u‖}: with v = αâ + w, β = ‖w‖, t = κ/√(1 − κ²), keep v
    if α ≥ tβ, else s·(tâ + w/β) with s = max(0, (αt + β)/(t² + 1))."""
    a = axis / (axis.norm() + _TINY)
    alpha = (v * a).sum()
    w = v - alpha * a
    beta = w.norm()
    if kappa >= 1.0:  # the cone is the ray along â
        return torch.clamp(alpha, min=0.0) * a
    t = kappa / (1.0 - kappa * kappa) ** 0.5
    if alpha >= t * beta:
        return v
    s = torch.clamp((alpha * t + beta) / (t * t + 1.0), min=0.0)
    return s * (t * a + w / (beta + _TINY))


def project_halfspace(v: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """Nearest point to v: [P] in {u : ⟨u, normal⟩ ≥ 0} (A-GEM's memory constraint)."""
    dot = (v * normal).sum()
    return v if dot >= 0 else v - (dot / (normal.pow(2).sum() + _TINY)) * normal


def project_step(v: torch.Tensor, g_safety: torch.Tensor, kappa: float,
                 g_mem: torch.Tensor | None, cycles: int) -> torch.Tensor:
    """The descent direction v: [P] projected onto the disparity cone, cyclically with g_mem's half-space."""
    for _ in range(cycles if g_mem is not None else 1):
        if g_mem is not None:
            v = project_halfspace(v, g_mem)
        v = project_cone(v, g_safety, kappa)
    return v


def apply_projected_step(model, optimizer, g_applied: torch.Tensor, g_safety: torch.Tensor | None,
                         g_mem: torch.Tensor | None, eps: float, cycles: int, sink: dict | None = None) -> None:
    """optimizer.step(), then rewrite the parameters so the realized step meets the constraints.
    g_applied, g_safety, g_mem: [P] in model.parameters() order; sink gets the realized step's diagnostics."""
    params = list(model.parameters())
    theta0 = torch.cat([p.data.view(-1) for p in params]).clone()
    optimizer.step()
    d = torch.cat([p.data.view(-1) for p in params]) - theta0
    if g_safety is not None:
        kappa = float(eps) / (float(g_applied.norm()) + _TINY) * (1.0 + _MARGIN)
        v = project_step(-d, g_safety, kappa, g_mem, cycles)
        if not torch.equal(v, -d):
            d = -v
            _write_params(params, theta0 + d)
    if sink is not None:
        record_realized_step(sink, d, g_applied, g_safety, g_mem, eps)


def _write_params(params: list, flat: torch.Tensor) -> None:
    """flat: [P], in model.parameters() order."""
    offset = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[offset:offset + n].view_as(p))
        offset += n
