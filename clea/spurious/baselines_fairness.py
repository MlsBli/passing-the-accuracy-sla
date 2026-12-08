"""Fairness baselines: GroupDRO (Sagawa et al., ICLR 2020) and a FaIRL-inspired adversarial MCR²
learner with replay (Roy Chowdhury & Chaturvedi, AAAI 2023)."""

import copy
import os
from functools import partial

import numpy as np
import torch
import torch.nn as nn

from clea.spurious.model import MLP, make_optimizer, make_scheduler, predict, batchnorm_eval
from clea.spurious.memory import EpisodicMemory
from clea.spurious.baselines_neural import run_epochs, task_loader
from clea.spurious.config import (
    MLP_EPOCHS, MLP_LR, MLP_WEIGHT_DECAY,
    MLP_HIDDEN_DIM, MLP_GRAD_CLIP,
    DRO_ETA, DRO_ADJ,
    FAIRL_LAMBDA, FAIRL_EPS, FAIRL_ADV_DIM, FAIRL_MEM_SIZE, FAIRL_MEM_BATCH,
    DEVICE,
)


# MCR² utilities for FAIRL

def _reg_logdet(M, ridge=1e-4):
    """log det(M + ridge·I)"""
    n = M.shape[0]
    return torch.logdet(M + ridge * torch.eye(n, dtype=M.dtype, device=M.device))


def _coding_rate(Z, n, eps):
    """R(Z) = ½ log det(I + d/(n·eps²) ZᵀZ) for features Z: [n, d]."""
    d = Z.shape[1]
    scale = d / (n * eps ** 2)
    return 0.5 * _reg_logdet(torch.eye(d, dtype=Z.dtype, device=Z.device) + scale * (Z.T @ Z))


def _mcr2(Z, group_labels, eps):
    """MCR² over groups with at least two samples."""
    n, d = Z.shape
    R = _coding_rate(Z, n, eps)
    Rc = torch.zeros(1, dtype=Z.dtype, device=Z.device).squeeze()
    for g in group_labels.unique():
        mask = group_labels == g
        n_g = int(mask.sum())
        if n_g < 2:
            continue
        Z_g = Z[mask]
        scale_g = d / (n_g * eps ** 2)
        Rc = Rc + (n_g / (2.0 * n)) * _reg_logdet(
            torch.eye(d, dtype=Z.dtype, device=Z.device) + scale_g * (Z_g.T @ Z_g)
        )
    return R - Rc


def _forgetting_loss(Z_cur, Z_frz, y_mem, eps):
    """FaIRL Eq. 5: encoder drift from the frozen copy, per target class."""
    total = torch.zeros(1, dtype=Z_cur.dtype, device=Z_cur.device).squeeze()
    for c in y_mem.unique():
        mask = y_mem == c
        n_c = int(mask.sum())
        if n_c < 2:
            continue
        Z_c, Z_bar_c = Z_cur[mask], Z_frz[mask]
        total = total + (_coding_rate(torch.cat([Z_c, Z_bar_c], dim=0), 2 * n_c, eps)
                         - 0.5 * (_coding_rate(Z_c, n_c, eps) + _coding_rate(Z_bar_c, n_c, eps)))
    return total


class GroupDRO:
    """Exponential group weights with the C/√n_g generalization adjustment."""
    def __init__(self, input_dim, eta=DRO_ETA, adj=DRO_ADJ, device=DEVICE):
        self.input_dim = input_dim
        self.eta = eta
        self.adj = adj
        self.device = device
        self.model = MLP(input_dim).to(device)
        self.optimizer = make_optimizer(self.model)
        self.criterion = nn.CrossEntropyLoss(reduction="none")

    # Re-initialized every task: a fairness reference, so its Acc-BWT is not forgetting.
    def _reset_model(self):
        self.model = MLP(self.input_dim).to(self.device)
        self.optimizer = make_optimizer(self.model)

    def train_task(self, X_train, y_train, s_train, epochs=MLP_EPOCHS):
        self._reset_model()

        groups = np.unique(s_train)
        group_counts = np.array([np.sum(s_train == g) for g in groups], dtype=np.float32)
        adj_values = torch.tensor([self.adj / np.sqrt(c) for c in group_counts],
                                  dtype=torch.float32, device=self.device)
        q = torch.ones(len(groups), device=self.device) / len(groups)

        loader = task_loader(X_train, y_train, s_train)
        scheduler = make_scheduler(self.optimizer, epochs)
        self.model.train()
        run_epochs(loader, scheduler, epochs,
                   partial(self._step, groups=groups, adj_values=adj_values, q=q))

    def _step(self, xb, yb, sb, groups, adj_values, q):
        """q ← q·exp(eta·(L_g + C/√n_g)), renormalized in place, then a clipped step on
        Σ_g q_g·L_g (Sagawa et al. 2020); q: [G]."""
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        self.optimizer.zero_grad()
        group_losses = self._group_losses(self.criterion(self.model(xb), yb), sb, groups)
        with torch.no_grad():
            q.mul_(torch.exp(self.eta * (group_losses + adj_values).detach()))
            q.div_(q.sum())
        loss = (q * group_losses).sum()
        loss.backward()
        # Clip like every other method so training budgets match.
        if os.environ.get("CLFAIR_LEGACY_GROUPDRO_NO_CLIP") != "1":
            nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()

    def _group_losses(self, per_sample_loss, sb, groups):
        """[G] mean loss per task group, 0 for a group absent from the batch."""
        group_losses = torch.zeros(len(groups), device=self.device)
        for gi, g in enumerate(groups):
            mask = sb == g
            if mask.sum() > 0:
                group_losses[gi] = per_sample_loss[mask].mean()
        return group_losses

    def predict(self, X):
        return predict(self.model, X, self.device)



class FAIRL:
    """FaIRL-inspired, not FaIRL; report its numbers only as an objective-level diagnostic. Deviations:
    weights carry forward across tasks, one discriminator step per encoder step (5 in the reference),
    and MCR² on unnormalized features, where it is unbounded below."""
    def __init__(self, input_dim, device=DEVICE, lam=FAIRL_LAMBDA, eps=FAIRL_EPS,
                 adv_dim=FAIRL_ADV_DIM, mem_size=FAIRL_MEM_SIZE, mem_batch=FAIRL_MEM_BATCH):
        self.input_dim = input_dim
        self.device = device
        self.lam = lam
        self.eps = eps
        self.adv_dim = adv_dim
        self.mem_batch_size = int(mem_batch)
        self.model = MLP(input_dim).to(device)
        self.adversary = None
        self.optimizer = None
        self.adv_optimizer = None
        self._frozen_model = None
        self.memory = EpisodicMemory(size_per_task=int(mem_size), device=device)

    def _reset_model(self):
        if self.optimizer is not None:
            return  # carry forward weights on tasks 1+
        self.model = MLP(self.input_dim).to(self.device)
        self.adversary = nn.Linear(MLP_HIDDEN_DIM, self.adv_dim).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
        self.adv_optimizer = torch.optim.AdamW(self.adversary.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)

    def _penultimate(self, x):
        # net[:8] ends at the second Dropout; net[8] is the final Linear.
        return self.model.net[:8](x)

    def train_task(self, X_train, y_train, s_train, epochs=MLP_EPOCHS):
        self._reset_model()
        if self.memory.get_random_batch(1) is not None:
            self._freeze_encoder()
        loader = task_loader(X_train, y_train, s_train)
        scheduler = make_scheduler(self.optimizer, epochs)
        self.model.train()
        self.adversary.train()
        run_epochs(loader, scheduler, epochs, self._step)

    def _freeze_encoder(self):
        """Frozen copy the forgetting loss measures drift from."""
        self._frozen_model = copy.deepcopy(self.model)
        self._frozen_model.eval()
        for p in self._frozen_model.parameters():
            p.requires_grad_(False)

    def _step(self, xb, yb, sb):
        """One discriminator step, then one encoder step; returns the encoder loss."""
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        self._adversary_step(xb, sb)

        self.optimizer.zero_grad()
        h = self._penultimate(xb)
        z_prime = self.adversary(h)
        logits = self.model.net[8](h)

        enc_loss = (
            nn.CrossEntropyLoss()(logits, yb)
            - _mcr2(h, yb, self.eps)                   # (a) task discriminability
            + self.lam * _mcr2(z_prime, sb, self.eps)  # (b) minimize group discriminability
        )
        mem = self.memory.get_random_batch(self.mem_batch_size)
        if mem is not None:
            enc_loss = self._with_replay(enc_loss, mem)

        enc_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return enc_loss.item()

    def _adversary_step(self, xb, sb):
        """D step: the adversary maximizes the MCR² group discriminability of detached features."""
        self.adv_optimizer.zero_grad()
        with torch.no_grad():
            h_det = self._penultimate(xb)
        adv_loss = -_mcr2(self.adversary(h_det), sb, self.eps)
        adv_loss.backward()
        nn.utils.clip_grad_norm_(self.adversary.parameters(), MLP_GRAD_CLIP)
        self.adv_optimizer.step()

    def _with_replay(self, enc_loss, mem):
        """enc_loss plus the memory batch's replay, group-discriminability and forgetting terms."""
        xm, ym, sm = mem
        # BatchNorm in eval mode for replay, as in A-GEM and DER++.
        with batchnorm_eval(self.model):
            hm = self._penultimate(xm)
            z_prime_m = self.adversary(hm)
            logits_m = self.model.net[8](hm)
            enc_loss = enc_loss + nn.CrossEntropyLoss()(logits_m, ym)
            enc_loss = enc_loss + self.lam * _mcr2(z_prime_m, sm, self.eps)
            h_frz = self._frozen_features(xm)
            return enc_loss + _forgetting_loss(hm, h_frz, ym, self.eps)

    @torch.no_grad()
    def _frozen_features(self, x):
        return self._frozen_model.net[:8](x)

    def remember(self, X, y, s):
        self.memory.add_task(X, y, s)

    def predict(self, X):
        return predict(self.model, X, self.device)
