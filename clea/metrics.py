"""Metrics with one formula in both suites. Import them from each suite's metrics.py, which
sets min_group_size (100 Spurious Shift, 20 Bias in Bios)."""

import numpy as np
from sklearn.metrics import recall_score


def task_accuracy(y_true, y_pred):
    return float((y_pred == y_true).mean())


def per_group_accuracy(y_true, y_pred, sensitive, min_group_size):
    """{group: macro recall over the classes present} for groups of at least min_group_size;
    absent classes would add phantom zero recalls."""
    groups = np.unique(sensitive)
    result = {}
    for g in groups:
        mask = sensitive == g
        if mask.sum() < min_group_size:
            continue
        yt, yp  = y_true[mask], y_pred[mask]
        present = np.unique(yt)
        result[int(g)] = float(recall_score(yt, yp, labels=present, average="macro", zero_division=0))
    return result


def group_loss_disparity(losses, sensitive, min_group_size: int) -> float:
    """max_g - min_g mean loss: the surrogate the projection methods and FSW steer on; NaN under two groups."""
    losses = np.asarray(losses); sensitive = np.asarray(sensitive)
    means = [float(losses[sensitive == g].mean()) for g in np.unique(sensitive)
             if (sensitive == g).sum() >= min_group_size]
    if len(means) < 2:
        return float("nan")
    return max(means) - min(means)


def conditional_group_loss_disparity(losses, y_true, sensitive, min_group_size: int) -> float:
    """Mean over classes y of max_g - min_g loss in cell (y, g); NaN if no class has two eligible cells."""
    losses = np.asarray(losses); y_true = np.asarray(y_true); sensitive = np.asarray(sensitive)
    gaps = []
    for c in np.unique(y_true):
        m = y_true == c
        means = [float(losses[m & (sensitive == g)].mean()) for g in np.unique(sensitive)
                 if int((m & (sensitive == g)).sum()) >= min_group_size]
        if len(means) >= 2:
            gaps.append(max(means) - min(means))
    return float(np.mean(gaps)) if gaps else float("nan")
