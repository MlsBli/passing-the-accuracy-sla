"""The MLP backbone every Spurious Shift method trains, with its optimizer and schedule."""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from clea.model import batchnorm_eval  # noqa: F401  (re-exported for the Spurious methods)
from clea.spurious.config import MLP_HIDDEN_DIM, MLP_DROPOUT, MLP_LR, MLP_WEIGHT_DECAY, \
                   MLP_WARMUP_EPOCHS, N_CLASSES, MLP_PATIENCE, MLP_MIN_DELTA


def _norm_layer(width):
    """CLFAIR_NORM: batch couples samples across groups through batch statistics; layer (as in BERT)
    and none do not, which tests whether the safety gradient depends on that coupling."""
    kind = os.environ.get("CLFAIR_NORM", "batch")
    if kind == "batch":
        return nn.BatchNorm1d(width)
    if kind == "layer":
        return nn.LayerNorm(width)
    if kind == "none":
        return nn.Identity()
    raise SystemExit(f"CLFAIR_NORM must be batch|layer|none, got {kind!r}")


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=MLP_HIDDEN_DIM, output_dim=N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            _norm_layer(hidden_dim),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(hidden_dim, hidden_dim),
            _norm_layer(hidden_dim),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)

    def get_flat_grad(self):
        return torch.cat([(torch.zeros_like(p.data) if p.grad is None else p.grad).view(-1)
                          for p in self.parameters()])

    def set_flat_grad(self, flat_grad):
        offset = 0
        for p in self.parameters():
            numel = p.numel()
            p.grad = flat_grad[offset: offset + numel].view(p.shape)
            offset += numel


def make_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)


def make_scheduler(optimizer, n_epochs):
    """Linear warmup for MLP_WARMUP_EPOCHS, then cosine annealing to 1% of peak LR."""
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=MLP_WARMUP_EPOCHS
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, n_epochs - MLP_WARMUP_EPOCHS), eta_min=MLP_LR * 0.01
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[MLP_WARMUP_EPOCHS]
    )


def has_converged(loss_history):
    """True once the last MLP_PATIENCE + 1 losses span less than MLP_MIN_DELTA."""
    if len(loss_history) < MLP_PATIENCE + 1:
        return False
    recent = loss_history[-(MLP_PATIENCE + 1):]
    return (max(recent) - min(recent)) < MLP_MIN_DELTA


def predict(model, X, device="cpu"):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(device))
        return logits.argmax(dim=1).cpu().numpy()


def per_sample_ce(model, X, y, device="cpu", batch_size=1024):
    """Per-sample CE [n] in eval mode, for surrogate validation."""
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    out = []
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            out.append(F.cross_entropy(model(X_t[i:i + batch_size].to(device)),
                                       y_t[i:i + batch_size].to(device),
                                       reduction="none").cpu())
    return torch.cat(out).numpy()
