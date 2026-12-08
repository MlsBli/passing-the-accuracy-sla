"""FAIR-GEM: A-GEM's memory projection alternated with a safety projection along ∇(L_worst - L_best).
Ablations: use_topk_dro, use_disparity=False (average-group gradient), dynamic_eps=False (eps = alpha)."""

from functools import partial

import torch
import torch.nn as nn

from clea.spurious.model import make_scheduler, batchnorm_eval
from clea.spurious.baselines_neural import AGEM, run_epochs, task_loader
from clea.steps import _clip_flat_grad, _diag_sink_or_none, step_with_audit
from clea.spurious.step_projection import apply_projected_step
from clea.spurious.config import (
    MLP_EPOCHS, DEVICE, MLP_GRAD_CLIP,
    FAIRGEM_TOP_K, FAIRGEM_ALPHA, FAIRGEM_BETA,
    FAIRGEM_MEM_SIZE, FAIRGEM_MEM_BATCH,
)
from clea.fairgem import (ProjectionLog, group_losses_no_grad, group_mean_losses, project_dual,
                          project_margin, unit)
from clea.safety import conditional_disparity, validate_disparity_mode


# Safety directions return (g_safety: [P] or None, gap, diag or None); their forwards run under
# batchnorm_eval so only the task forward updates BatchNorm.

def _gap_gradient(model, optimizer, xb, yb, sb):
    """∇(L_worst − L_best) over groups with >= 2 samples; no constraint when fewer than two groups."""
    optimizer.zero_grad()
    with batchnorm_eval(model):
        per_sample = nn.CrossEntropyLoss(reduction="none")(model(xb), yb)
        group_losses = group_mean_losses(per_sample, sb)
    if len(group_losses) < 2:
        return None, 0.0, None
    order = sorted(group_losses, key=lambda g: group_losses[g].item())
    best_g, worst_g = order[0], order[-1]
    gap = group_losses[worst_g] - group_losses[best_g]
    diag = {"best_group": int(best_g), "worst_group": int(worst_g),
            "loss_gap": float(gap.detach().item())}
    gap.backward()
    return model.get_flat_grad().clone(), gap.item(), diag


def _average_gradient(model, optimizer, xb, yb, sb):
    """∇ mean_g L_g; the reported gap stays worst − best so the eps schedule is unchanged."""
    optimizer.zero_grad()
    with batchnorm_eval(model):
        per_sample = nn.CrossEntropyLoss(reduction="none")(model(xb), yb)
        means = list(group_mean_losses(per_sample, sb).values())
        total = sum(means, torch.tensor(0.0, device=per_sample.device))
    if not means:
        return None, 0.0, None
    (total / len(means)).backward()
    gls = [m.item() for m in means]
    gap = (max(gls) - min(gls)) if len(gls) >= 2 else 0.0
    return model.get_flat_grad().clone(), gap, None


def _conditional_gradient(model, optimizer, xb, yb, sb):
    """∇ of the mean estimable within-label group-loss gap (safety.conditional_disparity)."""
    optimizer.zero_grad()
    with batchnorm_eval(model):
        per_sample = nn.CrossEntropyLoss(reduction="none")(model(xb), yb)
        disparity, n_labels = conditional_disparity(per_sample, yb, sb)
    if disparity is None:
        return None, 0.0, None
    val = float(disparity.detach().item())
    disparity.backward()
    return model.get_flat_grad().clone(), val, {"loss_gap": val, "conditioned_labels": n_labels}


def safety_gradient(model, optimizer, xb, yb, sb, use_disparity, disparity_mode):
    """The safety direction for one batch (xb: [B, d]; yb, sb: [B]) as (g_safety, gap, diag)."""
    if not use_disparity:
        return _average_gradient(model, optimizer, xb, yb, sb)
    if disparity_mode == "conditional":
        return _conditional_gradient(model, optimizer, xb, yb, sb)
    return _gap_gradient(model, optimizer, xb, yb, sb)


def step_optimizer(model, optimizer, g_applied, g_safety, g_mem, eps, cycles, post_adam, sink, n_steps):
    """post_adam also projects AdamW's realized step; otherwise step_with_audit."""
    if post_adam:
        apply_projected_step(model, optimizer, g_applied, g_safety, g_mem, eps, cycles, sink)
    else:
        step_with_audit(model, optimizer, g_applied, g_safety, g_mem, eps, sink, n_steps)


def sgd_optimizer(model, opt_lr):
    """SGD arm: no momentum or weight decay, so the step is exactly -lr * g_applied."""
    return torch.optim.SGD(model.parameters(), lr=opt_lr if opt_lr is not None else 1e-3)


def fit_logged(method, memory, epochs, X, y, s):
    """method._step over the task with a ProjectionLog, leaving its stats in method.proj_stats."""
    loader = task_loader(X, y, s)
    scheduler = make_scheduler(method.optimizer, epochs)
    method.model.train()
    log, sink = ProjectionLog(memory), _diag_sink_or_none()
    run_epochs(loader, scheduler, epochs, partial(method._step, log=log, sink=sink))
    method.proj_stats = log.stats(sink)


class FAIRGEM(AGEM):
    """Clip g, then project cyclically onto {g : gᵀg_mem ≥ 0} and {g : gᵀĝ_s ≥ eps_t},
    eps_t = min(alpha, beta · L_gap); Chaudhry et al. 2019 for the memory half-space."""

    def __init__(self, input_dim, device=DEVICE, top_k=FAIRGEM_TOP_K,
                 alpha=FAIRGEM_ALPHA, beta=FAIRGEM_BETA,
                 use_topk_dro=False, use_disparity=True, dynamic_eps=True,
                 proj_iters=15,
                 mem_size=FAIRGEM_MEM_SIZE, mem_batch=FAIRGEM_MEM_BATCH,
                 opt="adamw", opt_lr=None,
                 disparity_mode="unconditional", post_adam=False):
        super().__init__(input_dim, device, mem_size=mem_size, mem_batch=mem_batch)
        if opt == "sgd":
            self.optimizer = sgd_optimizer(self.model, opt_lr)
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
        # post_adam: project AdamW's realized step (step_projection.py).
        if post_adam and opt == "sgd":
            raise ValueError("post_adam projects AdamW's step; under plain SGD the step already satisfies it")
        self.post_adam = bool(post_adam)

    def _safety_gradient_topk(self, xb, yb, sb):
        """Ablation: top-k DRO on the current batch's worst-group samples."""
        criterion = nn.CrossEntropyLoss(reduction="none")
        # BatchNorm: auxiliary forwards must not update running stats, which no_grad() alone allows.
        with batchnorm_eval(self.model):
            group_losses = group_losses_no_grad(self.model, criterion, xb, yb, sb)
            if not group_losses:
                return None, 0.0, None
            worst_group = max(group_losses, key=group_losses.get)
            order = sorted(group_losses, key=group_losses.get)
            diag = {"best_group": int(order[0]), "worst_group": int(order[-1]),
                    "loss_gap": float(group_losses[order[-1]] - group_losses[order[0]])}
            mask = sb == worst_group
            xg, yg = xb[mask], yb[mask]
            with torch.no_grad():
                per_sample = criterion(self.model(xg), yg)
            top_idx = per_sample.topk(min(self.top_k, len(per_sample))).indices
            self.optimizer.zero_grad()
            dro_loss = nn.CrossEntropyLoss()(self.model(xg[top_idx]), yg[top_idx])
        dro_loss.backward()
        return self.model.get_flat_grad().clone(), dro_loss.item(), diag

    def _safety_gradient(self, xb, yb, sb):
        if self.use_topk_dro:
            return self._safety_gradient_topk(xb, yb, sb)
        return safety_gradient(self.model, self.optimizer, xb, yb, sb,
                               self.use_disparity, self.disparity_mode)

    def train_task(self, X_train, y_train, s_train, epochs=MLP_EPOCHS):
        fit_logged(self, True, epochs, X_train, y_train, s_train)

    def _step(self, xb, yb, sb, log, sink):
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        self.optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(self.model(xb), yb)
        loss.backward()
        g_task = self.model.get_flat_grad().clone()
        g_mem = self._memory_gradient(self.memory.get_random_batch(self.mem_batch_size))
        # Current batch only: memory would dilute the disparity signal.
        g_safety, dro_loss, diag = self._safety_gradient(xb, yb, sb)
        eps = min(self.alpha, self.beta * dro_loss) if self.dynamic_eps else self.alpha
        log.record(diag, dro_loss, eps, g_task, g_safety, g_mem)
        # Clip, then project: clipping after would shrink the margin to c*eps.
        g_applied = project_dual(_clip_flat_grad(g_task, MLP_GRAD_CLIP), g_mem, g_safety, eps,
                                 self.proj_iters, self._project_agem)
        self.model.set_flat_grad(g_applied)
        step_optimizer(self.model, self.optimizer, g_applied, g_safety, g_mem, eps,
                       self.proj_iters, self.post_adam, sink, log.n_steps)
        return loss.item()
