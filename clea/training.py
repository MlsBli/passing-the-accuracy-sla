"""Helpers both suites' train.py share."""

import time

import numpy as np
import torch


def time_now():
    """time.perf_counter() once queued GPU work has finished, so a task's runtime includes it."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def final_row(M):
    """M as floats with every row but the last set to NaN: the final model's results."""
    M = np.asarray(M, dtype=float)
    V = np.full_like(M, np.nan)
    V[-1, :] = M[-1, :]
    return V
