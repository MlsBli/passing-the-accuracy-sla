"""FSW (Park, Kim & Whang, KDD 2026): per epoch an LP picks w ∈ [0,1] minimizing Σ_y |l~(G_y0) − l~(G_y1)|/2 + λ·current loss,
l~(G) = l(G) − α·<ĝ_G, Σ_i w_i ĝ_i>, with closed-form last-layer gradients [b_i, b_i h_iᵀ], b_i = p_i − onehot(y_i)."""

from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from clea.bios.model import BertMLP, make_scheduler, has_converged, mask_logits, _x_tensor, _train_batch_size, batchnorm_eval
from clea.bios.baselines_neural import Learner
from clea.bios.memory import EpisodicMemory
from clea.fsw import group_vectors, lp_rows, pad_to_batches, sample_stats, solve_lp, weight_summary
from clea.bios import runctx
from clea.bios.config import (MLP_EPOCHS, MLP_GRAD_CLIP, DEVICE, AGEM_MEM_BATCH_SIZE, SEED,
                    FSW_ALPHA, FSW_LAMBDA, FSW_LAMBDA_OLD, FSW_TAU,
                    FSW_DROP_THRESHOLD, FSW_BATCH_SEED)


def _batch_seed() -> int:
    """--seed when CLFAIR_FSW_BATCH_SEED=run, else the fixed SEED the released runs used."""
    return runctx.effective_seed() if FSW_BATCH_SEED == "run" else SEED


class FSW(Learner):
    """Fairness-aware Sample Weighting (EO objective, |Z| = 2)."""

    def __init__(self, input_dim: int, device: str = DEVICE, bert_mode: bool = False,
                 bert_lr: float = None, alpha: float = FSW_ALPHA,
                 lmbd: float = FSW_LAMBDA, lmbd_old: float = FSW_LAMBDA_OLD,
                 tau: float = FSW_TAU):
        super().__init__(input_dim, device, bert_mode, bert_lr)
        self.alpha, self.lmbd, self.lmbd_old, self.tau = alpha, lmbd, lmbd_old, tau
        self.memory    = EpisodicMemory(device=device)
        self._pad_rng  = np.random.default_rng(_batch_seed())
        self.weight_stats = {}   # task_idx -> per-epoch weight diagnostics

    def remember(self, X: np.ndarray, y: np.ndarray, s: np.ndarray):
        self.memory.add_task(X, y, s)

    def _final_linear(self) -> nn.Linear:
        return (self.model.head if isinstance(self.model, BertMLP) else self.model.net)[-1]

    def _penultimate(self, xb: torch.Tensor) -> torch.Tensor:
        if isinstance(self.model, BertMLP):
            return self.model.head[:-1](self.model.encode(xb))
        return self.model.net[:-1](xb)

    def _stats(self, X_t: torch.Tensor, y_t: torch.Tensor, seen_classes: list[int] | None):
        """(loss, b_i = p_i − onehot(y_i), penultimate h_i) per sample, in eval mode as in the reference;
        leaves the model in eval mode, which train_task resets each epoch."""
        self.model.eval()
        return sample_stats(self._penultimate, lambda h: mask_logits(self._final_linear()(h), seen_classes),
                            X_t, y_t, self.device)

    def _compute_weights(self, X_t, y_t, s_t, seen_classes, current_classes):
        """Per-sample weights [len(X_t)] from the reference EO LP."""
        X_m, y_m, s_m = self.memory.get_all()
        loss_m, B_m, H_m = self._stats(X_m.cpu(), y_m.cpu(), seen_classes)
        loss_c, B_c, H_c = self._stats(X_t, y_t, seen_classes)

        # Buffer ∪ current: class-IL class sets are disjoint, so this matches the reference.
        y_all = torch.cat([y_m.cpu(), y_t])
        s_all = torch.cat([s_m.cpu(), s_t])
        loss_all = torch.cat([loss_m, loss_c])
        B_all, H_all = torch.cat([B_m, B_c]), torch.cat([H_m, H_c])
        old_classes = sorted(set(torch.unique(y_all).tolist()) - set(current_classes))
        groups = group_vectors(loss_all, B_all, H_all, y_all, s_all, old_classes + list(current_classes))

        # A class missing a group cell is dropped with a warning; the reference errors instead.
        ordered = [c for c in old_classes + list(current_classes)
                   if (c, 0) in groups and (c, 1) in groups]
        dropped = [c for c in old_classes + list(current_classes) if c not in ordered]
        if dropped:
            print(f"    [fsw] classes without both gender cells, excluded from LP: {dropped}")
        n = len(ordered)
        n_cur = sum(1 for c in ordered if c in set(current_classes))
        n_old = n - n_cur
        if n == 0 or n_cur == 0:
            return np.ones(len(X_t), dtype=np.float32)

        return solve_lp(*self._lp_coefficients(groups, ordered, n_old, n_cur, B_c, H_c))

    def _lp_coefficients(self, groups, ordered, n_old, n_cur, B_c, H_c):
        """lp_rows scaled by lambda; old classes get lambda_old, as in the reference: /(n − n_cur), /n_cur."""
        A, b, C, d = lp_rows(groups, ordered, self.alpha, B_c, H_c)
        C, d = self.lmbd * C, self.lmbd * d
        if n_old > 0:
            C[:n_old] *= self.lmbd_old / n_old
            d[:n_old] *= self.lmbd_old / n_old
        C[n_old:] /= n_cur
        d[n_old:] /= n_cur
        return A, b, C, d

    def train_task(self, X_train: np.ndarray, y_train: np.ndarray,
                   s_train: np.ndarray, epochs: int = MLP_EPOCHS,
                   seen_classes: list[int] | None = None):
        X_t = _x_tensor(X_train)
        y_t = torch.tensor(y_train, dtype=torch.long)
        s_t = torch.tensor(s_train, dtype=torch.long)
        task_idx = self.memory.num_tasks()
        current_classes = sorted(np.unique(y_train).tolist())
        batch_size = _train_batch_size(self.bert_mode)
        n_batches_full = int(np.ceil(len(X_t) / batch_size))

        scheduler = make_scheduler(self.optimizer, epochs, steps_per_epoch=n_batches_full)
        gen = torch.Generator()
        # Fixed batch order across seeds by default (disclosed in the appendix).
        gen.manual_seed(_batch_seed())
        self.weight_stats[task_idx] = []
        step = partial(self._step, task_idx=task_idx, seen_classes=seen_classes)

        epoch_losses = []
        for _ in range(epochs):
            loader = self._epoch_loader(X_t, y_t, s_t, s_train, task_idx, seen_classes,
                                        current_classes, batch_size, gen)
            self.model.train()
            batch_loss = 0.0
            for batch in loader:
                batch_loss += step(*batch)
                scheduler.step()
            epoch_losses.append(batch_loss / max(1, len(loader)))  # every weight under the threshold empties it
            if has_converged(epoch_losses):
                break

    def _epoch_loader(self, X_t, y_t, s_t, s_train, task_idx, seen_classes, current_classes,
                      batch_size, gen):
        """Batches of (x, y, w); task 0 is unweighted, as in the reference."""
        if task_idx == 0:
            return DataLoader(TensorDataset(X_t, y_t, torch.ones(len(X_t))), batch_size=batch_size,
                              shuffle=True, generator=gen, drop_last=False)
        w = self._compute_weights(X_t, y_t, s_t, seen_classes, current_classes)
        keep = w > FSW_DROP_THRESHOLD
        self.weight_stats[task_idx].append(weight_summary(w, keep, s_train))
        idx, drop_last = pad_to_batches(np.where(keep)[0], np.where(~keep)[0], batch_size, self._pad_rng)
        idx_t = torch.from_numpy(idx)
        w_t = torch.tensor(w, dtype=torch.float32)
        return DataLoader(TensorDataset(X_t[idx_t], y_t[idx_t], w_t[idx_t]), batch_size=batch_size,
                          shuffle=True, generator=gen, drop_last=drop_last)

    def _step(self, xb, yb, wb, task_idx, seen_classes):
        """Weighted CE (wb: [B]) + tau·memory CE after task 0."""
        xb, yb, wb = xb.to(self.device), yb.to(self.device), wb.to(self.device)
        self.optimizer.zero_grad()
        loss = (F.cross_entropy(mask_logits(self.model(xb), seen_classes), yb, reduction="none") * wb).mean()
        mem = (self.memory.get_random_batch(AGEM_MEM_BATCH_SIZE)
               if task_idx > 0 and self.tau > 0 else None)
        if mem is not None:
            X_mem, y_mem, _ = mem
            with batchnorm_eval(self.model):
                mem_loss = F.cross_entropy(mask_logits(self.model(X_mem), seen_classes), y_mem)
            loss = loss + self.tau * mem_loss
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), MLP_GRAD_CLIP)
        self.optimizer.step()
        return loss.item()

