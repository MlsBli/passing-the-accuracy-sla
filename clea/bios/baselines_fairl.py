"""FaIRL-inspired baseline (Basu Roy Chowdhury & Chaturvedi, AAAI 2023), z = normalize(encoder(x)):
L_D = CE(netD(z.detach()), s) FAIRL_D_STEP times, then L_G = −ΔR(z; Y) + λ·KL(netD(z) ‖ uniform) + CE."""

import os
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clea.bios.config import (
    MLP_HIDDEN_DIM, MLP_EPOCHS, MLP_LR, MLP_WEIGHT_DECAY,
    MLP_GRAD_CLIP, N_CLASSES, DEVICE,
    FAIRL_LAMBDA, FAIRL_EPS, FAIRL_ADV_DIM, FAIRL_D_STEP, BIOS_BERT_LR,
)
from clea.bios.model import make_scheduler, predict, mask_logits
from clea.bios.baselines_neural import task_loader, run_epochs


def _logdet(M):
    """logdet(M), or a zero (gradient-free) value when slogdet reports a non-positive sign."""
    sign, logabsdet = torch.slogdet(M)
    if sign <= 0:
        return torch.zeros(1, device=M.device, dtype=M.dtype).squeeze()
    return logabsdet


def _delta_r(Z, Y, num_classes, eps):
    """ΔR = R(Z) − R(Z|Y), R(Z) = ½ logdet(I + (d/nε) ZZᵀ), R(Z|Y) = Σ_k (n_k/2n) logdet(I + (d/n_k ε) Z_k Z_kᵀ);
    Yu et al. 2020. Z: [n, d] with L2-normalized rows."""
    Zt = Z.t()  # [d, n]
    d, n = Zt.shape
    I = torch.eye(d, device=Z.device)
    R = _logdet(I + d / (n * eps) * (Zt @ Zt.t())) / 2.0
    Pi = F.one_hot(Y, num_classes).float().to(Z.device)
    Rc = 0.0
    for j in range(Pi.shape[1]):
        Z_j = Zt[:, Pi[:, j] == 1]
        n_j = Z_j.shape[1]
        if n_j:
            Rc += (n_j / n) * _logdet(I + d / (n_j * eps) * (Z_j @ Z_j.t())) / 2.0
    return R - Rc


class _MLPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=MLP_HIDDEN_DIM, adv_dim=FAIRL_ADV_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, adv_dim),
        )

    def forward(self, x):
        return self.net(x)


class _BertEncoder(nn.Module):
    BERT_DIM = 768

    def __init__(self, adv_dim=FAIRL_ADV_DIM):
        super().__init__()
        from clea.bios.model import build_bert
        self.bert = build_bert()
        if os.environ.get("CLFAIR_NO_GRAD_CKPT") != "1":
            self.bert.gradient_checkpointing_enable()
        self.proj = nn.Linear(self.BERT_DIM, adv_dim)

    def forward(self, x):
        attention_mask = (x != 0).long()
        pooled = self.bert(x, attention_mask=attention_mask)[1]
        return self.proj(pooled)


class _Discriminator(nn.Module):
    def __init__(self, adv_dim=FAIRL_ADV_DIM, n_sensitive=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(adv_dim, adv_dim), nn.ReLU(), nn.Linear(adv_dim, n_sensitive),
        )

    def forward(self, z):
        return self.net(z)


class _FAIRLNet(nn.Module):
    """encoder → normalize → classifier as one module, so train.py's checkpoint and eval paths work."""
    def __init__(self, encoder, classifier):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier

    def encode(self, x):
        return F.normalize(self.encoder(x), dim=1)

    def forward(self, x):
        return self.classifier(self.encode(x))


class FaIRL:
    """Not FaIRL; report it as an objective-level diagnostic. Deviations: no ΔR(Z; S) term (debiasing is
    Adversarial Removal, Elazar & Goldberg); no episodic memory;
    _logdet returns a zero gradient on numerical failure."""

    def __init__(
        self,
        input_dim: int,
        device: str = DEVICE,
        eps: float = FAIRL_EPS,
        lam: float = FAIRL_LAMBDA,
        adv_dim: int = FAIRL_ADV_DIM,
        d_step: int = FAIRL_D_STEP,
        bert_mode: bool = False,
        bert_lr: float = None,
    ):
        self.input_dim = input_dim
        self.device = device
        self.eps = eps
        self.lam = lam
        self.adv_dim = adv_dim
        self.d_step = d_step
        self.bert_mode = bert_mode
        self.bert_lr = bert_lr if bert_lr is not None else BIOS_BERT_LR
        # Kept only so train.py's checkpoint collect/restore has the attribute.
        self._exemplars: list = []
        self._build()

    def _build(self):
        self.encoder = (_BertEncoder(self.adv_dim) if self.bert_mode
                        else _MLPEncoder(self.input_dim, MLP_HIDDEN_DIM, self.adv_dim)).to(self.device)
        self.classifier = nn.Linear(self.adv_dim, N_CLASSES).to(self.device)
        self.discriminator = _Discriminator(self.adv_dim, 2).to(self.device)
        if self.bert_mode:
            # BERT slow (FaIRL-main bert_lr=2e-5), heads faster.
            self.opt_enc = torch.optim.AdamW([
                {"params": self.encoder.bert.parameters(), "lr": self.bert_lr},
                {"params": self.encoder.proj.parameters(), "lr": MLP_LR},
            ], weight_decay=MLP_WEIGHT_DECAY)
        else:
            self.opt_enc = torch.optim.AdamW(
                self.encoder.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
        self.opt_cls = torch.optim.AdamW(
            self.classifier.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
        self.opt_disc = torch.optim.AdamW(
            self.discriminator.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
        self.model = _FAIRLNet(self.encoder, self.classifier).to(self.device)

    def train_task(self, X_train, y_train, s_train, epochs: int = MLP_EPOCHS,
                   seen_classes: list[int] | None = None):
        # Tabular only: bert_mode stays continual, as in FaIRL-main, since a reset would destroy pretrained BERT.
        if not self.bert_mode:
            self._build()
        loader = task_loader(self.bert_mode, X_train, y_train, s_train)
        sched_enc = make_scheduler(self.opt_enc, epochs, steps_per_epoch=len(loader))
        self.encoder.train(); self.classifier.train(); self.discriminator.train()
        run_epochs(loader, sched_enc, epochs, partial(self._step, seen_classes=seen_classes))
        self.encoder.eval(); self.classifier.eval()

    def _adversary_steps(self, z_det, sb):
        for _ in range(self.d_step):
            d_loss = F.cross_entropy(self.discriminator(z_det), sb)
            self.opt_disc.zero_grad()
            d_loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), MLP_GRAD_CLIP)
            self.opt_disc.step()

    def _step(self, xb, yb, sb, seen_classes):
        """Discriminator steps, then one step on −ΔR(Z, Y) + lam·KL(disc(Z) ‖ uniform) + CE."""
        xb, yb, sb = xb.to(self.device), yb.to(self.device), sb.to(self.device)
        with torch.no_grad():
            z_det = F.normalize(self.encoder(xb), dim=1)
        self._adversary_steps(z_det, sb)

        z = F.normalize(self.encoder(xb), dim=1)
        mcr_loss = -_delta_r(z, yb, N_CLASSES, self.eps)
        d_logp = F.log_softmax(self.discriminator(z), dim=1)
        unif = torch.full_like(d_logp, 1.0 / 2)
        adv_loss = F.kl_div(d_logp, unif, reduction="batchmean")
        cls_loss = F.cross_entropy(mask_logits(self.classifier(z), seen_classes), yb)

        loss = mcr_loss + self.lam * adv_loss + cls_loss
        self.opt_enc.zero_grad(); self.opt_cls.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.encoder.parameters(), MLP_GRAD_CLIP)
        nn.utils.clip_grad_norm_(self.classifier.parameters(), MLP_GRAD_CLIP)
        self.opt_enc.step(); self.opt_cls.step()
        return loss.item()

    def remember(self, X, y, s):
        """No-op: train.py calls remember on every method outside its NO_MEMORY list."""

    def predict(self, X, seen_classes: list[int] | None = None) -> np.ndarray:
        return predict(self.model, X, self.device, seen_classes=seen_classes)
