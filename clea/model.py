"""batchnorm_eval, under which every auxiliary forward pass runs so only the main forward
updates BatchNorm's running statistics."""

import os
from contextlib import contextmanager

import torch.nn as nn

# Auxiliary-pass BatchNorm: freeze = batch stats, no running update (published); eval = running
# stats (a different method, see norm_study.csv); legacy = updates running stats (diagnostic).
BN_MODES = ("freeze", "eval", "legacy")


@contextmanager
def batchnorm_eval(model):
    """Auxiliary passes leave BatchNorm alone, so methods with more of them stay comparable.
    CLFAIR_BN_MODE picks a BN_MODES entry; prior modes are restored, so nesting is safe."""
    mode = os.environ.get("CLFAIR_BN_MODE", "freeze")
    if mode not in BN_MODES:
        raise SystemExit(
            f"CLFAIR_BN_MODE must be {'|'.join(sorted(BN_MODES))}, got {mode!r}")
    if mode == "legacy":
        yield
        return
    bns = [m for m in model.modules()
           if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    with (_momentum_zero(bns) if mode == "freeze" else _eval_mode(bns)):
        yield


@contextmanager
def _momentum_zero(bns):
    # momentum=0 leaves running stats unchanged; restoring buffers by hand would bump their version and break backward().
    prior = [(m.momentum, m.num_batches_tracked.item()) for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, (mom, nb) in zip(bns, prior):
            m.momentum = mom
            m.num_batches_tracked.data.fill_(nb)  # integer buffer outside the backward graph, so .data is safe


@contextmanager
def _eval_mode(bns):
    prior = [m.training for m in bns]
    for m in bns:
        m.eval()
    try:
        yield
    finally:
        for m, was_training in zip(bns, prior):
            m.train(was_training)
