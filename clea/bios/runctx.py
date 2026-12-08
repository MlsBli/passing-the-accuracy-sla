"""Bias in Bios run context: writes to results/bios/ or results/bios/runs/seedN/ (--seed N).
A seed varies init, shuffling and the train/val split; the test split stays fixed."""

from __future__ import annotations

from clea import paths
from clea.runctx import RunContext, parse_seed  # noqa: F401  re-exported
from clea.bios import config as cfg

_CTX = RunContext(cfg, paths.BIOS, paths.BIOS_RUNS)
output_dir, apply_seed = _CTX.output_dir, _CTX.apply_seed
effective_seed, describe = _CTX.effective_seed, _CTX.describe


def data_seed(seed: int | None) -> int:
    return cfg.SEED if seed is None else seed
