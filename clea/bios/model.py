"""MLP and BertMLP backbones shared by every neural method; flat-gradient ops cover all parameters,
so projections act on the whole model."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

# CLFAIR_TF32=1: ~1.2-1.5x on BERT, results shift within seed noise, so set it for a whole campaign or never.
if os.environ.get("CLFAIR_TF32") == "1":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
import torch.nn.functional as F
from clea.model import batchnorm_eval  # noqa: F401  re-exported
from clea.bios.config import MLP_HIDDEN_DIM, MLP_DROPOUT, MLP_LR, MLP_WEIGHT_DECAY, N_CLASSES, MLP_PATIENCE, MLP_MIN_DELTA, BIOS_BERT_LR, MLP_BATCH_SIZE, BIOS_BERT_TRAIN_BATCH


class _FlatGrad:
    """get/set the gradient of every parameter as one flat vector [P], in parameters() order."""

    def get_flat_grad(self) -> torch.Tensor:
        return torch.cat([torch.zeros_like(p.data).view(-1) if p.grad is None else p.grad.view(-1)
                          for p in self.parameters()])

    def set_flat_grad(self, flat_grad: torch.Tensor):
        offset = 0
        for p in self.parameters():
            p.grad = flat_grad[offset: offset + p.numel()].view(p.shape)
            offset += p.numel()


class MLP(_FlatGrad, nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = MLP_HIDDEN_DIM, output_dim: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_bert():
    """CLFAIR_SKIP_PRETRAINED=1 builds from config only, for eval scripts that strictly restore a checkpoint
    (saves 54 × 440 MB loads per seed); train.py refuses it."""
    import io, transformers
    from transformers import BertModel as _BertModel, BertConfig as _BertConfig
    _prev = transformers.logging.get_verbosity()
    transformers.logging.set_verbosity_error()
    _old_stdout, sys.stdout = sys.stdout, io.StringIO()
    try:
        if os.environ.get("CLFAIR_SKIP_PRETRAINED") == "1":
            return _BertModel(_BertConfig.from_pretrained("bert-base-uncased"))
        return _BertModel.from_pretrained("bert-base-uncased")
    finally:
        sys.stdout = _old_stdout
        transformers.logging.set_verbosity(_prev)


def mask_logits(logits: torch.Tensor, seen_classes: list[int] | None) -> torch.Tensor:
    """Logits with unseen classes masked, so new-task CE doesn't suppress old classes; None keeps all."""
    if seen_classes is None:
        return logits
    mask = torch.full(logits.shape, float('-inf'), device=logits.device)
    mask[:, seen_classes] = 0.0
    return logits + mask


def _train_batch_size(bert_mode: bool) -> int:
    return BIOS_BERT_TRAIN_BATCH if bert_mode else MLP_BATCH_SIZE


def _x_tensor(X: np.ndarray) -> torch.Tensor:
    if X.dtype in (np.int32, np.int64):
        return torch.tensor(X, dtype=torch.long)
    return torch.tensor(X, dtype=torch.float32)


class BertMLP(_FlatGrad, nn.Module):
    """BERT pooler [768] → (Linear→BN→ReLU→Dropout) ×2 → N_CLASSES, with MLP's interface."""
    BERT_DIM = 768

    def __init__(self, hidden_dim: int = MLP_HIDDEN_DIM,
                 output_dim: int = N_CLASSES, dropout: float = MLP_DROPOUT):
        super().__init__()
        self.bert = build_bert()
        # Gradient checkpointing: ~40% less activation memory; CLFAIR_NO_GRAD_CKPT=1 trades it for ~1.3x speed.
        if os.environ.get("CLFAIR_NO_GRAD_CKPT") != "1":
            self.bert.gradient_checkpointing_enable()
        # CLFAIR_NORM=layer: stateless LayerNorm removes BatchNorm's last-task running-stats confound.
        norm_kind = os.environ.get("CLFAIR_NORM", "batch")
        _norms = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm, "none": nn.Identity}
        if norm_kind not in _norms:
            raise ValueError(f"CLFAIR_NORM={norm_kind!r}; expected batch|layer|none")
        _norm = _norms[norm_kind]
        self.head = nn.Sequential(
            nn.Linear(self.BERT_DIM, hidden_dim),
            _norm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            _norm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """BERT pooled-CLS output [B, 768]; the attention mask comes from non-pad tokens."""
        attention_mask = (x != 0).long()
        return self.bert(x, attention_mask=attention_mask)[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def make_model(input_dim: int, bert_mode: bool = False) -> nn.Module:
    if bert_mode:
        return BertMLP()
    return MLP(input_dim)


def make_optimizer(model: nn.Module, bert_lr: float = None):
    """AdamW; BertMLP gets separate BERT and head learning rates."""
    if isinstance(model, BertMLP):
        return torch.optim.AdamW([
            {"params": model.bert.parameters(), "lr": BIOS_BERT_LR if bert_lr is None else bert_lr,
             "weight_decay": MLP_WEIGHT_DECAY},
            {"params": model.head.parameters(), "lr": MLP_LR, "weight_decay": MLP_WEIGHT_DECAY},
        ])
    return torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)


def make_scheduler(optimizer, n_epochs: int, steps_per_epoch: int):
    """Per batch: linear warmup over 6% of the steps, then cosine to 0."""
    total_steps = max(1, int(n_epochs) * int(steps_per_epoch))
    if total_steps <= 1:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=0)
    warmup_steps = min(max(1, round(0.06 * total_steps)), total_steps - 1)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=0)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def has_converged(loss_history: list) -> bool:
    """The last MLP_PATIENCE + 1 epoch losses span less than MLP_MIN_DELTA."""
    recent = loss_history[-(MLP_PATIENCE + 1):]
    return len(loss_history) > MLP_PATIENCE and max(recent) - min(recent) < MLP_MIN_DELTA


def predict(model: nn.Module, X: "np.ndarray", device: str = "cpu",
            seen_classes: list[int] | None = None) -> "np.ndarray":
    """Argmax class of each row of X over the seen classes, in eval mode; [N] int64."""
    model.eval()
    X_t = _x_tensor(X)
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_t), 256):
            preds.append(mask_logits(model(X_t[i: i + 256].to(device)), seen_classes).argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


def predict_and_ce(model: nn.Module, X: "np.ndarray", y: "np.ndarray", device: str = "cpu",
                   seen_classes: list[int] | None = None):
    """(predictions [N], per-sample CE [N]) from one eval-mode pass; CLFAIR_EVAL_BATCH sets the batch."""
    batch_size = int(os.environ.get("CLFAIR_EVAL_BATCH", "1024"))
    model.eval()
    X_t = _x_tensor(X)
    y_t = torch.tensor(y, dtype=torch.long)
    preds, losses = [], []
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            logits = mask_logits(model(X_t[i:i + batch_size].to(device)), seen_classes)
            preds.append(logits.argmax(dim=1).cpu())
            losses.append(F.cross_entropy(logits, y_t[i:i + batch_size].to(device),
                                          reduction="none").cpu())
    return torch.cat(preds).numpy(), torch.cat(losses).numpy()
