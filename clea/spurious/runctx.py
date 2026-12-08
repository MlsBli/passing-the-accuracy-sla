"""Spurious Shift run context: output under results/spurious/ or runs/seedN/ (--seed N).
A seed sets model init, shuffling and the synthetic dataset draw."""

from __future__ import annotations

from clea import paths
from clea.runctx import RunContext, parse_seed  # noqa: F401  (callers use runctx.parse_seed)
from clea.spurious import config as cfg

_CTX = RunContext(cfg, paths.SPURIOUS, paths.SPURIOUS_RUNS)
output_dir, out_path, apply_seed = _CTX.output_dir, _CTX.out_path, _CTX.apply_seed
effective_seed, describe = _CTX.effective_seed, _CTX.describe


def data_seed(seed: int | None) -> int:
    return cfg.SPURIOUS_SEED if seed is None else seed
