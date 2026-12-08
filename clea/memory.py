"""Episodic memory stratified by sensitive group, shared by both suites.
Stratified: 5 slots per group, the rest proportional; groups under 10 samples are skipped."""

import numpy as np
import torch


class EpisodicMemory:
    """Draws use a private RNG, so a method's buffer doesn't depend on what earlier methods drew."""

    def __init__(self, size_per_task, stratified, device, seed):
        self.size_per_task = size_per_task
        self.stratified    = stratified
        self.device        = device
        # Seeded by --seed: one buffer per run, shared by every method so it isn't a confound.
        self.rng           = np.random.default_rng(seed)

        self.X_buf = []
        self.y_buf = []
        self.s_buf = []
        self.z_buf = []  # stored logits for DER++ replay

        self._X_flat = None
        self._y_flat = None
        self._s_flat = None
        self._z_flat = None

    def _rebuild_flat(self):
        if self.X_buf:
            self._X_flat = torch.cat(self.X_buf)
            self._y_flat = torch.cat(self.y_buf)
            self._s_flat = torch.cat(self.s_buf)
        if self.z_buf:
            self._z_flat = torch.cat(self.z_buf)

    def _stratified_sample(self, s):
        groups, counts = np.unique(s, return_counts=True)
        eligible = [(g, c) for g, c in zip(groups, counts) if c >= 10]
        if not eligible:
            return self.rng.choice(len(s), min(self.size_per_task, len(s)), replace=False)

        total = sum(c for _, c in eligible)
        min_slots = 5
        slots = {g: min_slots for g, _ in eligible}
        remaining = self.size_per_task - min_slots * len(eligible)
        for g, c in eligible:
            slots[g] += int(remaining * c / total)

        indices = []
        for g, _ in eligible:
            g_idx = np.where(s == g)[0]
            indices.append(self.rng.choice(g_idx, min(slots[g], len(g_idx)), replace=False))
        return np.concatenate(indices)

    def _store(self, X, y, s):
        idx = self._stratified_sample(s) if self.stratified else \
              self.rng.choice(len(X), min(self.size_per_task, len(X)), replace=False)
        x_dtype = torch.long if X.dtype in (np.int32, np.int64) else torch.float32
        self.X_buf.append(torch.tensor(X[idx], dtype=x_dtype).to(self.device))
        self.y_buf.append(torch.tensor(y[idx], dtype=torch.long).to(self.device))
        self.s_buf.append(torch.tensor(s[idx], dtype=torch.long).to(self.device))
        return idx

    def add_task(self, X, y, s):
        self._store(X, y, s)
        self._rebuild_flat()

    def add_task_with_logits(self, X, y, s, logits):
        idx = self._store(X, y, s)
        self.z_buf.append(logits[idx].detach().to(self.device))
        self._rebuild_flat()

    def get_all(self):
        if self._X_flat is None:
            return None
        return self._X_flat, self._y_flat, self._s_flat

    def _draw(self, batch_size):
        n = self._X_flat.shape[0]
        return torch.as_tensor(self.rng.permutation(n)[:min(batch_size, n)], dtype=torch.long)

    def get_random_batch(self, batch_size):
        if self._X_flat is None:
            return None
        idx = self._draw(batch_size)
        return self._X_flat[idx], self._y_flat[idx], self._s_flat[idx]

    def get_random_batch_with_logits(self, batch_size):
        if self._X_flat is None:
            return None
        idx = self._draw(batch_size)
        return self._X_flat[idx], self._y_flat[idx], self._s_flat[idx], self._z_flat[idx]

    def num_tasks(self):
        return len(self.X_buf)

    def total_size(self):
        return sum(x.shape[0] for x in self.X_buf)

    def group_counts(self):
        if not self.s_buf:
            return {}
        s_all = torch.cat(self.s_buf).cpu().numpy()
        groups, counts = np.unique(s_all, return_counts=True)
        return dict(zip(groups.tolist(), counts.tolist()))
