"""FSW (Park, Kim & Whang, KDD 2026), domain-incremental: per epoch an LP picks w in [0,1]^m minimizing
sum_y |lhat(G_y0) - lhat(G_y1)|/2 + lambda * mean_y lhat(G_y); clea/bios/fsw.py has the derivation."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from clea.spurious.model import (MLP, make_optimizer, make_scheduler, has_converged,
                   predict, batchnorm_eval)
from clea.spurious.memory import EpisodicMemory
from clea.fsw import group_vectors, lp_rows, pad_to_batches, sample_stats, solve_lp, weight_summary
from clea.spurious.config import (MLP_EPOCHS, MLP_BATCH_SIZE, MLP_GRAD_CLIP, DEVICE, SEED,
                    MEMORY_SIZE_PER_TASK, AGEM_MEM_BATCH_SIZE,
                    FSW_ALPHA, FSW_LAMBDA, FSW_TAU, FSW_DROP_THRESHOLD)


class FSW:
    def __init__(self, input_dim, device=DEVICE, alpha=FSW_ALPHA, lmbd=FSW_LAMBDA,
                 tau=FSW_TAU, mem_size=MEMORY_SIZE_PER_TASK,
                 mem_batch=AGEM_MEM_BATCH_SIZE):
        self.device = device
        self.alpha = alpha
        self.lmbd = lmbd
        self.tau = tau
        self.mem_batch_size = int(mem_batch)
        self.model = MLP(input_dim).to(device)
        self.optimizer = make_optimizer(self.model)
        self.memory = EpisodicMemory(size_per_task=int(mem_size), device=device)
        self._pad_rng = np.random.default_rng(SEED)
        self.weight_stats = {}   # task_idx -> per-epoch weight diagnostics

    def remember(self, X, y, s):
        self.memory.add_task(X, y, s)

    def _stats(self, X_t, y_t):
        """loss: [N], b_i = p_i - onehot(y_i): [N, C], penultimate h_i: [N, H], in eval mode."""
        self.model.eval()
        return sample_stats(self.model.net[:-1], self.model.net[-1], X_t, y_t, self.device)

    def _compute_weights(self, X_t, y_t, s_t):
        if self.alpha == 0:   # reference early-exit: no gradient term
            return np.ones(len(X_t), dtype=np.float32)
        X_m, y_m, s_m = self.memory.get_all()
        loss_m, B_m, H_m = self._stats(X_m.cpu(), y_m.cpu())
        loss_c, B_c, H_c = self._stats(X_t, y_t)

        y_all = torch.cat([y_m.cpu(), y_t])
        s_all = torch.cat([s_m.cpu(), s_t])
        loss_all = torch.cat([loss_m, loss_c])
        B_all, H_all = torch.cat([B_m, B_c]), torch.cat([H_m, H_c])

        classes = sorted(torch.unique(y_all).tolist())
        groups = group_vectors(loss_all, B_all, H_all, y_all, s_all, classes)
        ordered = [c for c in classes if (c, 0) in groups and (c, 1) in groups]
        n = len(ordered)
        if n == 0:
            return np.ones(len(X_t), dtype=np.float32)
        A, b, C, d = lp_rows(groups, ordered, self.alpha, B_c, H_c)
        # Domain-IL: every class is current, so lambda / n and lambda_old is unused.
        return solve_lp(A, b, (self.lmbd / n) * C, (self.lmbd / n) * d)

    def train_task(self, X_train, y_train, s_train, epochs=MLP_EPOCHS):
        X_t = torch.tensor(X_train, dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.long)
        s_t = torch.tensor(s_train, dtype=torch.long)
        task_idx = self.memory.num_tasks()
        criterion = nn.CrossEntropyLoss(reduction="none")
        scheduler = make_scheduler(self.optimizer, epochs)
        self.weight_stats[task_idx] = []

        epoch_losses = []
        for _ in range(epochs):
            loader = self._epoch_loader(X_t, y_t, s_t, s_train, task_idx)
            self.model.train()
            batch_loss = 0.0
            for xb, yb, wb in loader:
                batch_loss += self._step(xb, yb, wb, criterion, task_idx)
            scheduler.step()
            epoch_losses.append(batch_loss / max(1, len(loader)))
            if has_converged(epoch_losses):
                break

    def _epoch_loader(self, X_t, y_t, s_t, s_train, task_idx):
        """(x, y, w) batches: unit weights on task 0, else the LP's weights on kept samples."""
        if task_idx == 0:
            return DataLoader(TensorDataset(X_t, y_t, torch.ones(len(X_t))),
                              batch_size=MLP_BATCH_SIZE, shuffle=True, drop_last=False)
        w = self._compute_weights(X_t, y_t, s_t)
        keep = w > FSW_DROP_THRESHOLD
        self.weight_stats[task_idx].append(weight_summary(w, keep, s_train))
        idx, drop_last = pad_to_batches(np.where(keep)[0], np.where(~keep)[0], MLP_BATCH_SIZE, self._pad_rng)
        idx_t = torch.from_numpy(idx)
        ds = TensorDataset(X_t[idx_t], y_t[idx_t], torch.tensor(w, dtype=torch.float32)[idx_t])
        return DataLoader(ds, batch_size=MLP_BATCH_SIZE, shuffle=True, drop_last=drop_last)

    def _step(self, xb, yb, wb, criterion, task_idx):
        """mean(w_i·l_i) + tau·CE on memory after task 0; wb: [B] sample weights."""
        xb, yb, wb = xb.to(self.device), yb.to(self.device), wb.to(self.device)
        self.optimizer.zero_grad()
        loss = (criterion(self.model(xb), yb) * wb).mean()
        if task_idx > 0 and self.tau > 0:
            loss = self._with_replay(loss)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()

    def _with_replay(self, loss):
        mem = self.memory.get_random_batch(self.mem_batch_size)
        if mem is None:
            return loss
        X_mem, y_mem, _ = mem
        with batchnorm_eval(self.model):
            return loss + self.tau * F.cross_entropy(self.model(X_mem), y_mem)

    def predict(self, X):
        return predict(self.model, X, self.device)

