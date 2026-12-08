"""Cross-seed helpers both suites' aggregate.py use."""

from __future__ import annotations

import glob
import itertools
import os

import numpy as np


def requested_seeds(argv: list[str]) -> list[int] | None:
    if "--seeds" not in argv:
        return None
    values = [int(a) for a in itertools.takewhile(lambda a: not a.startswith("--"), argv[argv.index("--seeds") + 1:])]
    if not values:
        raise SystemExit("--seeds requires at least one integer")
    return values


def seed_dirs(runs, requested: list[int] | None = None) -> list[str]:
    if requested is not None:
        return [os.path.join(runs, f"seed{seed}") for seed in requested]
    dirs = sorted(
        glob.glob(os.path.join(runs, "seed*")),
        key=lambda p: int(os.path.basename(p).removeprefix("seed")),
    )
    return [d for d in dirs if os.path.isdir(d)]


def sample_std(vals) -> float:
    """Sample std (ddof=1); NaN for a single seed rather than a fake 0.0."""
    vals = np.asarray(vals, dtype=float)
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def backward_transfer(matrix: np.ndarray, *, fairness: bool = False) -> float:
    """Mean final-vs-learned change; reverse the sign for fairness gaps."""
    matrix = np.asarray(matrix, dtype=float)
    final = matrix[-1, :-1]
    learned = np.diag(matrix)[:-1]
    valid = np.isfinite(final) & np.isfinite(learned)
    if not valid.any():
        return float("nan")
    delta = learned[valid] - final[valid] if fairness else final[valid] - learned[valid]
    return float(delta.mean())
