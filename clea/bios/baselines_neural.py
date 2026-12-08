"""Bias in Bios continual-learning baselines: JointRetrain, Finetune, A-GEM and DER++, plus the Learner
scaffold every method shares. Each _step takes one optimizer step on a task_loader batch and returns its loss."""

from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from clea.bios.model import (make_model, make_optimizer, make_scheduler, has_converged,
                   predict, mask_logits, _x_tensor, _train_batch_size,
                   batchnorm_eval)
from clea.bios.memory import EpisodicMemory
from clea.steps import _clip_flat_grad
from clea.bios.config import MLP_EPOCHS, MLP_GRAD_CLIP, DEVICE, AGEM_MEM_BATCH_SIZE, DERPP_ALPHA, DERPP_BETA
from clea.bios import runctx


def task_loader(bert_mode, X, *labels):
    """Seeded shuffled batches of (x, *labels [B]); x is [B, L] token ids under bert_mode, else [B, d]."""
    g = torch.Generator()
    g.manual_seed(runctx.effective_seed())  # --seed varies batch order
    return DataLoader(TensorDataset(_x_tensor(X), *(torch.tensor(a, dtype=torch.long) for a in labels)),
                      batch_size=_train_batch_size(bert_mode), shuffle=True, generator=g)


def run_epochs(loader, scheduler, epochs, step):
    """Up to `epochs` passes of step(*batch), stopping early once the epoch-mean loss flattens."""
    epoch_losses = []
    for _ in range(epochs):
        batch_loss = 0.0
        for batch in loader:
            batch_loss += step(*batch)
            scheduler.step()
        epoch_losses.append(batch_loss / len(loader))
        if has_converged(epoch_losses):
            break


def derpp_replay(loss, model, memory, alpha, beta, seen_classes):
    """loss + alpha·MSE(f(x_d), z_d) + beta·CE(f(x_r), y_r); Buzzega et al. 2020.
    Two independent memory batches, as published; one shared batch would correlate the terms."""
    mem_distill = memory.get_random_batch_with_logits(AGEM_MEM_BATCH_SIZE)
    mem_replay = memory.get_random_batch_with_logits(AGEM_MEM_BATCH_SIZE)
    if mem_distill is None:
        return loss
    xd, _yd, _sd, zd = mem_distill
    xr, yr, _sr, _zr = mem_replay
    with batchnorm_eval(model):
        logits_d = model(xd)
        logits_r = model(xr)
    if seen_classes is not None:
        mse = F.mse_loss(logits_d[:, seen_classes], zd[:, seen_classes])
    else:
        mse = F.mse_loss(logits_d, zd)
    return loss + alpha * mse + beta * nn.CrossEntropyLoss()(mask_logits(logits_r, seen_classes), yr)


class Learner:
    """A model and its AdamW, trained by fit() over seeded task_loader batches; predict() masks unseen classes."""

    def __init__(self, input_dim: int, device: str = DEVICE, bert_mode: bool = False, bert_lr: float = None):
        self.input_dim, self.device, self.bert_mode, self.bert_lr = input_dim, device, bert_mode, bert_lr
        self.new_model()

    def new_model(self):
        self.model = make_model(self.input_dim, self.bert_mode).to(self.device)
        self.optimizer = make_optimizer(self.model, bert_lr=self.bert_lr)

    def fit(self, epochs, seen_classes, X, *labels, **step_kwargs):
        """Per-batch schedule and early stopping around self._step(*batch, seen_classes, **step_kwargs)."""
        loader = task_loader(self.bert_mode, X, *labels)
        scheduler = make_scheduler(self.optimizer, epochs, steps_per_epoch=len(loader))
        self.model.train()
        run_epochs(loader, scheduler, epochs, partial(self._step, seen_classes=seen_classes, **step_kwargs))

    def predict(self, X: np.ndarray, seen_classes: list[int] | None = None) -> np.ndarray:
        return predict(self.model, X, self.device, seen_classes=seen_classes)


class Finetune(Learner):

    def train_task(self, X_train: np.ndarray, y_train: np.ndarray,
                   epochs: int = MLP_EPOCHS, seen_classes: list[int] | None = None):
        self.fit(epochs, seen_classes, X_train, y_train)

    def _step(self, xb, yb, seen_classes):
        xb, yb = xb.to(self.device), yb.to(self.device)
        self.optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(mask_logits(self.model(xb), seen_classes), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()


class JointRetrain(Finetune):
    """ERM reference: retrains from scratch on every task seen so far."""

    def __init__(self, input_dim: int, device: str = DEVICE, bert_mode: bool = False, bert_lr: float = None):
        super().__init__(input_dim, device, bert_mode, bert_lr)
        self.all_X: list[np.ndarray] = []
        self.all_y: list[np.ndarray] = []

    def train_task(self, X_train: np.ndarray, y_train: np.ndarray,
                   epochs: int = MLP_EPOCHS, seen_classes: list[int] | None = None):
        self.all_X.append(X_train)
        self.all_y.append(y_train)
        X_all, y_all = np.concatenate(self.all_X), np.concatenate(self.all_y)
        self.new_model()
        super().train_task(X_all, y_all, epochs, seen_classes)


class AGEM(Learner):
    """g̃ = g − (gᵀg_mem / g_memᵀg_mem)·g_mem when gᵀg_mem < 0; Chaudhry et al. 2019. FAIRGEM subclasses it."""

    def __init__(self, input_dim: int, device: str = DEVICE, bert_mode: bool = False, bert_lr: float = None):
        super().__init__(input_dim, device, bert_mode, bert_lr)
        self.memory = EpisodicMemory(device=device)

    def remember(self, X: np.ndarray, y: np.ndarray, s: np.ndarray):
        self.memory.add_task(X, y, s)

    def _project_agem(self, g_task: torch.Tensor, g_mem: torch.Tensor) -> torch.Tensor:
        dot = (g_task * g_mem).sum()
        if dot < 0:
            g_task = g_task - (dot / (g_mem.pow(2).sum() + 1e-8)) * g_mem
        return g_task

    def train_task(self, X_train: np.ndarray, y_train: np.ndarray,
                   s_train: np.ndarray = None, epochs: int = MLP_EPOCHS,
                   seen_classes: list[int] | None = None):
        self.fit(epochs, seen_classes, X_train, y_train)

    def _memory_gradient(self, mem, seen_classes):
        """CE gradient [P] on a memory batch."""
        X_mem, y_mem, _ = mem
        self.optimizer.zero_grad()
        with batchnorm_eval(self.model):
            nn.CrossEntropyLoss()(mask_logits(self.model(X_mem), seen_classes), y_mem).backward()
        return self.model.get_flat_grad().clone()

    def _step(self, xb, yb, seen_classes):
        xb, yb = xb.to(self.device), yb.to(self.device)
        self.optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(mask_logits(self.model(xb), seen_classes), yb)
        loss.backward()
        g_task = self.model.get_flat_grad().clone()
        mem = self.memory.get_random_batch(AGEM_MEM_BATCH_SIZE)
        if mem is not None:
            g_task = self._project_agem(g_task, self._memory_gradient(mem, seen_classes))
        self.model.set_flat_grad(_clip_flat_grad(g_task, MLP_GRAD_CLIP))
        self.optimizer.step()
        return loss.item()


class DERpp(Learner):
    """L = CE(x_t) + alpha·MSE(f(x_mem), z_mem) + beta·CE(x_mem); Buzzega et al. 2020. Fair-DER++ minus the projection."""

    def __init__(self, input_dim: int, device: str = DEVICE, alpha: float = DERPP_ALPHA,
                 beta: float = DERPP_BETA, bert_mode: bool = False, bert_lr: float = None):
        super().__init__(input_dim, device, bert_mode, bert_lr)
        self.alpha, self.beta = alpha, beta
        self.memory = EpisodicMemory(device=device)

    def train_task(self, X_train: np.ndarray, y_train: np.ndarray, s_train: np.ndarray = None,
                   epochs: int = MLP_EPOCHS, seen_classes: list[int] | None = None):
        self.fit(epochs, seen_classes, X_train, y_train)

    def _step(self, xb, yb, seen_classes):
        xb, yb = xb.to(self.device), yb.to(self.device)
        self.optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(mask_logits(self.model(xb), seen_classes), yb)
        loss = derpp_replay(loss, self.model, self.memory, self.alpha, self.beta, seen_classes)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()

    def remember(self, X: np.ndarray, y: np.ndarray, s: np.ndarray):
        """Store (X, y, s) with the logits the model gives them now; call right after train_task."""
        self.model.eval()
        X_t = _x_tensor(X)
        with torch.no_grad():
            logits = torch.cat([self.model(X_t[i:i + 256].to(self.device)).cpu() for i in range(0, len(X_t), 256)])
        self.model.train()
        self.memory.add_task_with_logits(X, y, s, logits)
