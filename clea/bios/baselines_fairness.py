"""Bias in Bios fairness baseline: GroupDRO (Sagawa et al., ICLR 2020)."""

import numpy as np
import torch
import torch.nn as nn

from clea.bios.model import mask_logits
from clea.bios.baselines_neural import Learner
from clea.bios.config import MLP_EPOCHS, MLP_GRAD_CLIP, DRO_ETA, DRO_ADJ, DEVICE


class GroupDRO(Learner):
    """q_g ← q_g·exp(eta·(L_g + adj/√n_g)), q ← q/Σq, loss = Σ_g q_g·L_g; Sagawa et al. 2020.
    The size adjustment enters only the weight update, as in their code."""

    def __init__(self, input_dim: int, eta: float = DRO_ETA, adj: float = DRO_ADJ, device: str = DEVICE,
                 bert_mode: bool = False, bert_lr: float = None):
        super().__init__(input_dim, device, bert_mode, bert_lr)
        self.eta, self.adj = eta, adj

    def train_task(self, X_train: np.ndarray, y_train: np.ndarray, s_train: np.ndarray,
                   epochs: int = MLP_EPOCHS, seen_classes: list[int] | None = None):
        # Tabular mode re-initializes every task (Acc-BWT then reflects single-task dynamics); bert_mode is
        # continual, matching FaIRL's sequential setup.
        if not self.bert_mode:
            self.new_model()
        groups = np.unique(s_train)
        group_idx = {g: i for i, g in enumerate(groups)}
        group_counts = np.array([np.sum(s_train == g) for g in groups], dtype=np.float32)
        adj_values = torch.tensor([self.adj / np.sqrt(c) if c > 0 else 0.0 for c in group_counts],
                                  dtype=torch.float32, device=self.device)
        q = torch.ones(len(groups), device=self.device) / len(groups)
        self.fit(epochs, seen_classes, X_train, y_train, s_train, group_idx=group_idx, adj_values=adj_values, q=q)

    def _step(self, xb, yb, sb, group_idx, adj_values, q, seen_classes):
        """One step on Σ_g q_g L_g after updating q: [G] in place; an absent group's loss is 0."""
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        self.optimizer.zero_grad()
        per_sample_loss = nn.CrossEntropyLoss(reduction="none")(mask_logits(self.model(xb), seen_classes), yb)
        group_losses = torch.zeros(len(group_idx), device=self.device)
        for g, gi in group_idx.items():
            mask = sb == g
            if mask.sum() > 0:
                group_losses[gi] = per_sample_loss[mask].mean()
        with torch.no_grad():
            q.mul_(torch.exp(self.eta * (group_losses + adj_values).detach()))
            q.div_(q.sum())
        loss = (q * group_losses).sum()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()
