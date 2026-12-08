"""Fair-DER++: L = CE(x_t) + alpha·MSE(f(x_mem), z_mem) + beta·CE(x_mem), then g projected so
gᵀû_safety ≥ eps_t, eps_t = min(eps_alpha, eps_beta·L_DRO). Replay retains memory, so one constraint suffices."""

import numpy as np
import torch.nn as nn

from clea.bios.model import mask_logits
from clea.bios.baselines_neural import DERpp, derpp_replay
from clea.steps import _clip_flat_grad, step_with_audit
from clea.fairgem import project_margin, unit
from clea.bios.fairgem import fit_logged, safety_gradient
from clea.bios.config import (MLP_EPOCHS, MLP_GRAD_CLIP, DEVICE, FAIRDERPP_ALPHA, FAIRDERPP_BETA,
                              FAIRDERPP_EPS_ALPHA, FAIRDERPP_EPS_BETA)
from clea.safety import validate_disparity_mode


class FairDERpp(DERpp):

    def __init__(self, input_dim: int, device: str = DEVICE, alpha: float = FAIRDERPP_ALPHA,
                 beta: float = FAIRDERPP_BETA, eps_alpha: float = FAIRDERPP_EPS_ALPHA,
                 eps_beta: float = FAIRDERPP_EPS_BETA, bert_mode: bool = False, bert_lr: float = None,
                 disparity_mode: str = "unconditional"):
        self.disparity_mode = validate_disparity_mode(disparity_mode)
        super().__init__(input_dim, device, alpha, beta, bert_mode, bert_lr)
        self.eps_alpha, self.eps_beta = eps_alpha, eps_beta
        self._ema_group_loss = {}  # group -> loss EMA; used only when SAFETY_EMA > 0

    def train_task(self, X_train: np.ndarray, y_train: np.ndarray, s_train: np.ndarray,
                   epochs: int = MLP_EPOCHS, seen_classes: list[int] | None = None):
        fit_logged(self, False, epochs, seen_classes, X_train, y_train, s_train)

    def _step(self, xb, yb, sb, seen_classes, log, sink):
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        self.optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(mask_logits(self.model(xb), seen_classes), yb)
        loss = derpp_replay(loss, self.model, self.memory, self.alpha, self.beta, seen_classes)
        loss.backward()
        g_der = self.model.get_flat_grad().clone()

        g_safety, dro_loss, diag = safety_gradient(self.model, self.optimizer, xb, yb, sb, True,
                                                   self.disparity_mode, seen_classes, self._ema_group_loss)
        eps = min(self.eps_alpha, self.eps_beta * dro_loss)
        log.record(diag, dro_loss, eps, g_der, g_safety, None)
        g = g_der if g_safety is None else project_margin(g_der, unit(g_safety), eps)
        g_applied = _clip_flat_grad(g, MLP_GRAD_CLIP)
        self.model.set_flat_grad(g_applied)
        step_with_audit(self.model, self.optimizer, g_applied, g_safety, None, eps, sink, log.n_steps)
        return loss.item()
