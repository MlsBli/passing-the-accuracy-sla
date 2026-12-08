"""Joint retraining, fine-tuning, A-GEM and DER++ on the shared MLP, plus the shared loop train_task → run_epochs.
Every method's _step(xb: [B, d], yb[, sb]: [B]) takes one optimizer step and returns its loss."""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from clea.spurious.model import (MLP, make_optimizer, make_scheduler, has_converged, predict,
                   batchnorm_eval)
from clea.spurious.memory import EpisodicMemory
from clea.steps import _clip_flat_grad
from clea.spurious.config import (
    MLP_EPOCHS, MLP_BATCH_SIZE, MLP_GRAD_CLIP, DEVICE,
    MEMORY_SIZE_PER_TASK, AGEM_MEM_BATCH_SIZE,
    DERPP_ALPHA, DERPP_BETA, DERPP_MEM_SIZE, DERPP_MEM_BATCH,
)


def task_loader(X, *labels):
    """Shuffled MLP_BATCH_SIZE batches of (x: [B, d] float32, then one [B] long per labels array)."""
    return DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32),
                                    *(torch.tensor(a, dtype=torch.long) for a in labels)),
                      batch_size=MLP_BATCH_SIZE, shuffle=True)


def run_epochs(loader, scheduler, epochs, step):
    """Up to `epochs` passes of step(*batch) -> loss, stopping once has_converged() on the epoch means."""
    epoch_losses = []
    for _ in range(epochs):
        batch_loss = 0.0
        for batch in loader:
            batch_loss += step(*batch)
        scheduler.step()
        epoch_losses.append(batch_loss / len(loader))
        if has_converged(epoch_losses):
            break


def derpp_replay(loss, model, memory, mem_batch_size, alpha, beta):
    """loss + alpha·MSE(f(x_d), z_d) + beta·CE(f(x_r), y_r): DER++'s replay terms (Buzzega et al. 2020).
    Two independent memory draws as in the paper; CLFAIR_LEGACY_DER_REPLAY=1 reuses one.
    """
    mem_distill = memory.get_random_batch_with_logits(mem_batch_size)
    mem_replay = (mem_distill if os.environ.get("CLFAIR_LEGACY_DER_REPLAY") == "1"
                  else memory.get_random_batch_with_logits(mem_batch_size))
    if mem_distill is None:
        return loss
    xd, _yd, _sd, zd = mem_distill
    xr, yr, _sr, _zr = mem_replay
    with batchnorm_eval(model):
        logits_d = model(xd)
        logits_r = model(xr)
    return loss + alpha * F.mse_loss(logits_d, zd.detach()) + beta * F.cross_entropy(logits_r, yr)


def remember_with_logits(model, memory, X, y, s, device):
    """Store a task in memory with the logits the model gives it now, for DER++ distillation."""
    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(X_t)
    model.train()
    memory.add_task_with_logits(X, y, s, logits)


class Finetune:
    """Sequential fine-tuning, the forgetting lower bound."""

    def __init__(self, input_dim, device=DEVICE):
        self.input_dim = input_dim
        self.device    = device
        self.model     = MLP(input_dim).to(device)
        self.optimizer = make_optimizer(self.model)
        self.criterion = nn.CrossEntropyLoss()

    def train_task(self, X_train, y_train, epochs=MLP_EPOCHS):
        loader = task_loader(X_train, y_train)
        scheduler = make_scheduler(self.optimizer, epochs)
        self.model.train()
        run_epochs(loader, scheduler, epochs, self._step)

    def _step(self, xb, yb):
        xb, yb = xb.to(self.device), yb.to(self.device)
        self.optimizer.zero_grad()
        loss = self.criterion(self.model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()

    def predict(self, X):
        return predict(self.model, X, self.device)


class JointRetrain(Finetune):
    """Full-data reference: a fresh model retrained on every task seen so far."""
    def __init__(self, input_dim, device=DEVICE):
        super().__init__(input_dim, device)
        self.all_X = []
        self.all_y = []

    def train_task(self, X_train, y_train, epochs=MLP_EPOCHS):
        self.all_X.append(X_train)
        self.all_y.append(y_train)
        X_all, y_all = np.concatenate(self.all_X), np.concatenate(self.all_y)

        self.model = MLP(self.input_dim).to(self.device)
        self.optimizer = make_optimizer(self.model)
        super().train_task(X_all, y_all, epochs)


class AGEM:
    """g̃ = g − (gᵀg_ref / g_refᵀg_ref)·g_ref when gᵀg_ref < 0; Chaudhry et al. 2019. FAIRGEM subclasses it."""
    def __init__(self, input_dim, device=DEVICE,
                 mem_size=MEMORY_SIZE_PER_TASK, mem_batch=AGEM_MEM_BATCH_SIZE):
        self.device = device
        self.mem_batch_size = int(mem_batch)
        self.model = MLP(input_dim).to(device)
        self.optimizer = make_optimizer(self.model)
        self.criterion = nn.CrossEntropyLoss()
        self.memory = EpisodicMemory(size_per_task=int(mem_size), device=device)

    def remember(self, X, y, s):
        self.memory.add_task(X, y, s)

    def _project_agem(self, g_task, g_mem):
        dot = (g_task * g_mem).sum()
        if dot < 0:
            g_task = g_task - (dot / (g_mem.pow(2).sum() + 1e-8)) * g_mem
        return g_task

    def _memory_gradient(self, mem):
        """g_ref: [P], the replay-loss gradient on memory batch mem, or None without one."""
        if mem is None:
            return None
        X_mem, y_mem, _ = mem
        self.optimizer.zero_grad()
        with batchnorm_eval(self.model):
            self.criterion(self.model(X_mem), y_mem).backward()
        return self.model.get_flat_grad().clone()

    def train_task(self, X_train, y_train, s_train, epochs=MLP_EPOCHS):
        loader = task_loader(X_train, y_train, s_train)
        scheduler = make_scheduler(self.optimizer, epochs)
        self.model.train()
        run_epochs(loader, scheduler, epochs, self._step)

    def _step(self, xb, yb, _sb):
        xb, yb = xb.to(self.device), yb.to(self.device)
        self.optimizer.zero_grad()
        loss = self.criterion(self.model(xb), yb)
        loss.backward()
        g_task = self.model.get_flat_grad().clone()
        g_mem = self._memory_gradient(self.memory.get_random_batch(self.mem_batch_size))
        if g_mem is not None:
            g_task = self._project_agem(g_task, g_mem)
        self.model.set_flat_grad(_clip_flat_grad(g_task, MLP_GRAD_CLIP))
        self.optimizer.step()
        return loss.item()

    def predict(self, X):
        return predict(self.model, X, self.device)


class DERpp:
    """Task loss + derpp_replay's distillation and label-replay terms; Buzzega et al. 2020."""
    def __init__(self, input_dim, device=DEVICE,
                 alpha=DERPP_ALPHA, beta=DERPP_BETA,
                 mem_size=DERPP_MEM_SIZE, mem_batch=DERPP_MEM_BATCH):
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.mem_batch_size = int(mem_batch)
        self.model = MLP(input_dim).to(device)
        self.optimizer = make_optimizer(self.model)
        self.memory = EpisodicMemory(size_per_task=int(mem_size), device=device)

    def train_task(self, X_train, y_train, _s_train, epochs=MLP_EPOCHS):
        loader = task_loader(X_train, y_train)
        scheduler = make_scheduler(self.optimizer, epochs)
        self.model.train()
        run_epochs(loader, scheduler, epochs, self._step)

    def _step(self, xb, yb):
        xb, yb = xb.to(self.device), yb.to(self.device)
        self.optimizer.zero_grad()
        loss = derpp_replay(nn.CrossEntropyLoss()(self.model(xb), yb), self.model, self.memory,
                            self.mem_batch_size, self.alpha, self.beta)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()

    def remember(self, X, y, s):
        remember_with_logits(self.model, self.memory, X, y, s, self.device)

    def predict(self, X):
        return predict(self.model, X, self.device)
