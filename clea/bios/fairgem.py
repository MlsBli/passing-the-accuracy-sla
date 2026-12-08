"""FAIR-GEM: A-GEM plus a safety gradient g_worst − g_best, margin eps_t = min(alpha, beta * L_DRO),
and cyclic projection onto the memory and safety half-spaces."""

import numpy as np
import torch
import torch.nn as nn

from clea.bios.model import mask_logits, batchnorm_eval
from clea.bios.baselines_neural import AGEM
from clea.steps import _clip_flat_grad, _diag_sink_or_none, step_with_audit
from clea.bios.config import (
    MLP_EPOCHS, DEVICE,
    FAIRGEM_TOP_K, FAIRGEM_ALPHA, FAIRGEM_BETA,
    MLP_GRAD_CLIP, AGEM_MEM_BATCH_SIZE,
)
from clea.bios import config
from clea.fairgem import ProjectionLog, group_losses_no_grad, group_mean_losses, project_dual
from clea.safety import conditional_disparity, validate_disparity_mode


def _rank_values(group_losses, ema_state):
    # SAFETY_EMA > 0 ranks by an EMA, since the batch gap is below its noise; the gradient still uses the batch.
    ema_m = float(config.SAFETY_EMA)
    rank_vals = {g: l.item() for g, l in group_losses.items()}
    if ema_m <= 0.0:
        return rank_vals
    for g, v in rank_vals.items():
        ema_state[g] = ema_m * ema_state.get(g, v) + (1.0 - ema_m) * v
    return {g: ema_state[g] for g in rank_vals}


def _gap_gradient(model, optimizer, xb, yb, sb, seen_classes, ema_state):
    """(∇(L_worst − L_best): [P], gap, diag), or (None, 0.0, None) under two groups with two samples."""
    optimizer.zero_grad()
    # BatchNorm: the safety pass must not update running stats a second time per step.
    with batchnorm_eval(model):
        logits = mask_logits(model(xb), seen_classes)
        per_sample = nn.CrossEntropyLoss(reduction="none")(logits, yb)
        group_losses = group_mean_losses(per_sample, sb)
    if len(group_losses) < 2:
        # One group: disparity is undefined, so skip the constraint.
        return None, 0.0, None
    rank_vals = _rank_values(group_losses, ema_state)
    sorted_gs = sorted(rank_vals, key=rank_vals.get)
    best_g, worst_g = sorted_gs[0], sorted_gs[-1]
    disparity_loss = group_losses[worst_g] - group_losses[best_g]
    diag = {
        "best_group": int(best_g),
        "worst_group": int(worst_g),
        "loss_gap": float(disparity_loss.detach().item()),
    }
    disparity_loss.backward()
    return model.get_flat_grad().clone(), float(rank_vals[worst_g] - rank_vals[best_g]), diag


def _conditional_gradient(model, optimizer, xb, yb, sb, seen_classes):
    """(∇ mean within-label group-loss gap: [P], gap, diag)."""
    optimizer.zero_grad()
    with batchnorm_eval(model):
        logits = mask_logits(model(xb), seen_classes)
        per_sample = nn.CrossEntropyLoss(reduction="none")(logits, yb)
        disparity, n_labels = conditional_disparity(per_sample, yb, sb)
    if disparity is None:
        return None, 0.0, None
    val = float(disparity.detach().item())
    disparity.backward()
    return model.get_flat_grad().clone(), val, {"loss_gap": val, "conditioned_labels": n_labels}


def _average_gradient(model, optimizer, xb, yb, sb, seen_classes):
    """(∇ mean of group-mean losses: [P], that loss, None)."""
    optimizer.zero_grad()
    with batchnorm_eval(model):
        logits = mask_logits(model(xb), seen_classes)
        per_sample = nn.CrossEntropyLoss(reduction="none")(logits, yb)
        group_losses = group_mean_losses(per_sample, sb)
    if not group_losses:
        return None, 0.0, None
    total_loss = sum(group_losses.values(), torch.tensor(0.0, device=per_sample.device))
    n = len(group_losses)
    (total_loss / n).backward()
    return model.get_flat_grad().clone(), (total_loss / n).item(), None


def safety_gradient(model, optimizer, xb, yb, sb, use_disparity, disparity_mode, seen_classes, ema_state):
    """The safety direction for one batch as (g_safety: [P] or None, gap, diag or None)."""
    if not use_disparity:
        return _average_gradient(model, optimizer, xb, yb, sb, seen_classes)
    if disparity_mode == "conditional":
        return _conditional_gradient(model, optimizer, xb, yb, sb, seen_classes)
    return _gap_gradient(model, optimizer, xb, yb, sb, seen_classes, ema_state)


def fit_logged(method, memory, epochs, seen_classes, X, y, s):
    """method.fit with a ProjectionLog, leaving its stats (and any CLFAIR_STEP_DIAG audit) in method.proj_stats."""
    log, sink = ProjectionLog(memory), _diag_sink_or_none()
    method.fit(epochs, seen_classes, X, y, s, log=log, sink=sink)
    method.proj_stats = log.stats(sink)


class FAIRGEM(AGEM):
    """15 cyclic projections toward g_memᵀΔθ ≥ 0 and g_safetyᵀΔθ ≥ eps_t; no Dykstra correction, so not
    the nearest feasible point. Ablations: use_topk_dro, use_disparity=False, dynamic_eps=False."""
    def __init__(
        self,
        input_dim: int,
        device: str = DEVICE,
        top_k: int = FAIRGEM_TOP_K,
        alpha: float = FAIRGEM_ALPHA,
        beta: float = FAIRGEM_BETA,
        use_topk_dro: bool = False,
        use_disparity: bool = True,
        dynamic_eps: bool = True,
        proj_iters: int = 15,
        bert_mode: bool = False,
        bert_lr: float = None,
        disparity_mode: str = "unconditional",
    ):
        super().__init__(input_dim, device, bert_mode=bert_mode, bert_lr=bert_lr)
        self.top_k = top_k
        self.alpha = alpha
        self.beta = beta
        self.use_topk_dro = use_topk_dro
        self.use_disparity = use_disparity
        self.dynamic_eps = dynamic_eps
        self.proj_iters = int(proj_iters)
        if self.proj_iters < 1:
            raise ValueError("proj_iters must be at least 1")
        self.disparity_mode = validate_disparity_mode(disparity_mode)
        self._ema_group_loss = {}  # group -> loss EMA; used only when SAFETY_EMA > 0

    def _safety_gradient_topk(self, xb, yb, sb):
        """(∇ CE on the worst group's top_k hardest samples: [P], loss, diag)."""
        sc = self._seen_classes
        criterion = nn.CrossEntropyLoss(reduction="none")
        group_losses = group_losses_no_grad(lambda x: mask_logits(self.model(x), sc), criterion, xb, yb, sb)
        if not group_losses:
            return None, 0.0, None
        sorted_gs = sorted(group_losses, key=group_losses.get)
        best_g, worst_g = sorted_gs[0], sorted_gs[-1]
        diag = {
            "best_group": int(best_g),
            "worst_group": int(worst_g),
            "loss_gap": float(group_losses[worst_g] - group_losses[best_g]),
        }

        # Ties: max keeps the first group.
        gmask = sb == max(group_losses, key=group_losses.get)
        xg, yg = xb[gmask], yb[gmask]
        with torch.no_grad():
            per_sample = criterion(mask_logits(self.model(xg), sc), yg)
        k = min(self.top_k, len(per_sample))
        top_idx = per_sample.topk(k).indices

        self.optimizer.zero_grad()
        dro_loss = nn.CrossEntropyLoss()(mask_logits(self.model(xg[top_idx]), sc), yg[top_idx])
        dro_loss.backward()
        return self.model.get_flat_grad().clone(), dro_loss.item(), diag

    def _safety_gradient(self, xb, yb, sb):
        if self.use_topk_dro:
            return self._safety_gradient_topk(xb, yb, sb)
        return safety_gradient(self.model, self.optimizer, xb, yb, sb, self.use_disparity,
                               self.disparity_mode, self._seen_classes, self._ema_group_loss)

    def train_task(self, X_train: np.ndarray, y_train: np.ndarray,
                   s_train: np.ndarray, epochs: int = MLP_EPOCHS,
                   seen_classes: list[int] | None = None):
        self._seen_classes = seen_classes
        fit_logged(self, True, epochs, seen_classes, X_train, y_train, s_train)

    def _step(self, xb, yb, sb, seen_classes, log, sink):
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        self.optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(mask_logits(self.model(xb), seen_classes), yb)
        loss.backward()
        g_task = self.model.get_flat_grad().clone()

        mem_batch = self.memory.get_random_batch(AGEM_MEM_BATCH_SIZE)
        g_mem = self._memory_gradient(mem_batch, seen_classes) if mem_batch is not None else None
        g_safety, dro_loss, diag = self._safety_gradient(xb, yb, sb)
        eps = min(self.alpha, self.beta * dro_loss) if self.dynamic_eps else self.alpha
        log.record(diag, dro_loss, eps, g_task, g_safety, g_mem)
        g_applied = _clip_flat_grad(project_dual(g_task, g_mem, g_safety, eps, self.proj_iters,
                                                 self._project_agem), MLP_GRAD_CLIP)
        self.model.set_flat_grad(g_applied)
        step_with_audit(self.model, self.optimizer, g_applied, g_safety, g_mem, eps, sink, log.n_steps)
        return loss.item()
