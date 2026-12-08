"""Ablation: DER++ + lambda * (L_worst - L_best) in place of Fair-DER++'s projection; same model,
optimizer, replay, memory budget and group-loss surrogate."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from clea.spurious.config import (DERPP_ALPHA, DERPP_BETA, DERPP_FAIR_LAMBDA, DERPP_MEM_BATCH,
                                  DERPP_MEM_SIZE, DEVICE, MLP_EPOCHS, MLP_GRAD_CLIP)
from clea.spurious.memory import EpisodicMemory
from clea.spurious.model import MLP, make_optimizer, make_scheduler, predict
from clea.spurious.baselines_neural import derpp_replay, remember_with_logits, run_epochs, task_loader


def group_loss_gap(losses, groups, min_group_size=2):
    """Max minus min group-mean loss over groups with >= min_group_size samples; None if fewer than two."""
    means = [losses[groups == g].mean() for g in groups.unique() if int((groups == g).sum()) >= min_group_size]
    if len(means) < 2:
        return None
    values = torch.stack(means)
    return values.max() - values.min()


class DERppPenalty:
    def __init__(self, input_dim, device=DEVICE, alpha=DERPP_ALPHA, beta=DERPP_BETA,
                 fairness_weight=DERPP_FAIR_LAMBDA, mem_size=DERPP_MEM_SIZE, mem_batch=DERPP_MEM_BATCH):
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.fairness_weight = fairness_weight
        self.mem_batch_size = int(mem_batch)
        self.model = MLP(input_dim).to(device)
        self.optimizer = make_optimizer(self.model)
        self.memory = EpisodicMemory(size_per_task=int(mem_size), device=device)

    def train_task(self, X_train, y_train, s_train, epochs=MLP_EPOCHS):
        loader = task_loader(X_train, y_train, s_train)
        scheduler = make_scheduler(self.optimizer, epochs)
        self.model.train()
        run_epochs(loader, scheduler, epochs, self._step)

    def _step(self, xb, yb, sb):
        """One clipped step on CE + lambda·gap + DER++ replay."""
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        self.optimizer.zero_grad()
        per_sample = F.cross_entropy(self.model(xb), yb, reduction="none")
        loss = per_sample.mean()
        gap = group_loss_gap(per_sample, sb)
        if gap is not None:
            loss = loss + self.fairness_weight * gap
        loss = derpp_replay(loss, self.model, self.memory, self.mem_batch_size, self.alpha, self.beta)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()

    def remember(self, X, y, s):
        remember_with_logits(self.model, self.memory, X, y, s, self.device)

    def predict(self, X):
        return predict(self.model, X, self.device)
