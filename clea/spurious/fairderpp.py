"""Fair-DER++: DER++ plus fairgem.py's safety projection; retention stays in DER++'s replay loss.
Ablations: use_disparity=False, dynamic_eps=False, project=False (no safety pass; a zero margin still projects)."""

import torch.nn as nn

from clea.spurious.memory import EpisodicMemory
from clea.spurious.model import MLP, make_optimizer, predict
from clea.spurious.baselines_neural import derpp_replay, remember_with_logits
from clea.steps import _clip_flat_grad
from clea.spurious.fairgem import fit_logged, project_margin, safety_gradient, sgd_optimizer, step_optimizer, unit
from clea.spurious.config import (
    MLP_EPOCHS, MLP_GRAD_CLIP, DEVICE,
    FAIRDERPP_ALPHA, FAIRDERPP_BETA,
    FAIRDERPP_EPS_ALPHA, FAIRDERPP_EPS_BETA,
    FAIRDERPP_MEM_SIZE, FAIRDERPP_MEM_BATCH,
)
from clea.safety import validate_disparity_mode


class FairDERpp:
    """DER++ gradient projected onto {g : gᵀĝ_s ≥ eps_t}, eps_t = min(eps_alpha, eps_beta · L_gap)."""

    def __init__(
        self,
        input_dim: int,
        device: str = DEVICE,
        alpha: float = FAIRDERPP_ALPHA,
        beta: float = FAIRDERPP_BETA,
        eps_alpha: float = FAIRDERPP_EPS_ALPHA,
        eps_beta: float = FAIRDERPP_EPS_BETA,
        mem_size: int = FAIRDERPP_MEM_SIZE,
        mem_batch: int = FAIRDERPP_MEM_BATCH,
        dynamic_eps: bool = True,
        use_disparity: bool = True,
        opt: str = "adamw",
        opt_lr: float | None = None,
        disparity_mode: str = "unconditional",
        project: bool = True,
        post_adam: bool = False,
    ):
        self.device = device
        self.project = project
        # post_adam: project AdamW's realized step (step_projection.py).
        if post_adam and (opt == "sgd" or not project):
            raise ValueError("post_adam projects AdamW's step onto the disparity constraint; "
                             "it needs opt='adamw' and project=True")
        self.post_adam = bool(post_adam)
        self.alpha = alpha
        self.beta = beta
        self.eps_alpha = eps_alpha
        self.eps_beta = eps_beta
        self.dynamic_eps = dynamic_eps
        self.use_disparity = use_disparity
        self.disparity_mode = validate_disparity_mode(disparity_mode)
        self.mem_batch_size = int(mem_batch)
        self.model = MLP(input_dim).to(device)
        self.optimizer = make_optimizer(self.model)
        if opt == "sgd":
            self.optimizer = sgd_optimizer(self.model, opt_lr)
        self.memory = EpisodicMemory(size_per_task=int(mem_size), device=device)

    def train_task(self, X_train, y_train, s_train, epochs=MLP_EPOCHS):
        fit_logged(self, False, epochs, X_train, y_train, s_train)

    def _step(self, xb, yb, sb, log, sink):
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        self.optimizer.zero_grad()
        loss = derpp_replay(nn.CrossEntropyLoss()(self.model(xb), yb), self.model, self.memory,
                            self.mem_batch_size, self.alpha, self.beta)
        loss.backward()
        g_der = self.model.get_flat_grad().clone()
        if not self.project:
            self.model.set_flat_grad(_clip_flat_grad(g_der, MLP_GRAD_CLIP))
            self.optimizer.step()
            return loss.item()

        g_safety, dro_loss, diag = safety_gradient(self.model, self.optimizer, xb, yb, sb,
                                                   self.use_disparity, self.disparity_mode)
        eps = min(self.eps_alpha, self.eps_beta * dro_loss) if self.dynamic_eps else self.eps_alpha
        log.record(diag, dro_loss, eps, g_der, g_safety, None)
        # Clip, then project, as in fairgem.py.
        g_applied = _clip_flat_grad(g_der, MLP_GRAD_CLIP)
        if g_safety is not None:
            g_applied = project_margin(g_applied, unit(g_safety), eps)
        self.model.set_flat_grad(g_applied)
        step_optimizer(self.model, self.optimizer, g_applied, g_safety, None, eps,
                       1, self.post_adam, sink, log.n_steps)
        return loss.item()

    def remember(self, X, y, s):
        remember_with_logits(self.model, self.memory, X, y, s, self.device)

    def predict(self, X):
        return predict(self.model, X, self.device)
