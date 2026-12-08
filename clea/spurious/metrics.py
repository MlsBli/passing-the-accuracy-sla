"""Spurious Shift metrics; groups under min_group_size are excluded from fairness gaps.
Names overlap clea/bios/metrics.py but the formulas differ, so values do not compare across suites."""

from functools import partial

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from clea import metrics
from clea.aggregation import backward_transfer as _bwt
from clea.metrics import task_accuracy  # noqa: F401  (re-exported)
from clea.spurious.config import N_CLASSES

per_group_accuracy = partial(metrics.per_group_accuracy, min_group_size=100)
group_loss_disparity = partial(metrics.group_loss_disparity, min_group_size=100)
conditional_group_loss_disparity = partial(metrics.conditional_group_loss_disparity, min_group_size=100)


def accuracy_parity_gap(y_true, y_pred, sensitive, min_group_size=100):
    groups = np.unique(sensitive)
    accs = [balanced_accuracy_score(y_true[sensitive == g], y_pred[sensitive == g])
              for g in groups if (sensitive == g).sum() >= min_group_size]
    return float(max(accs) - min(accs)) if len(accs) >= 2 else float("nan")


def equalized_odds_gap(y_true, y_pred, sensitive, min_group_size=100):
    """max(TPR gap, FPR gap); NaN when fewer than two groups are measurable."""
    groups = np.unique(sensitive)
    tprs, fprs = [], []
    for g in groups:
        pos_mask = (sensitive == g) & (y_true == 1)
        neg_mask = (sensitive == g) & (y_true == 0)
        if pos_mask.sum() >= min_group_size:
            tprs.append((y_pred[pos_mask] == 1).mean())
        if neg_mask.sum() >= min_group_size:
            fprs.append((y_pred[neg_mask] == 1).mean())
    if len(tprs) < 2 or len(fprs) < 2:
        return float("nan")
    return max(float(max(tprs) - min(tprs)), float(max(fprs) - min(fprs)))


def top_class_rate_gap(y_pred, sensitive, min_group_size=100):
    """Demographic-parity proxy: max - min rate of predicting the top class."""
    top_class = N_CLASSES - 1
    groups = np.unique(sensitive)
    rates = [(y_pred[sensitive == g] == top_class).mean()
                 for g in groups if (sensitive == g).sum() >= min_group_size]
    return float(max(rates) - min(rates)) if len(rates) >= 2 else float("nan")


def backward_transfer(acc_matrix):
    """mean_i A[T-1, i] - A[i, i] (negative = forgetting); NaN without a diagonal, as in results_test.npz."""
    return _bwt(acc_matrix)


def fairness_backward_transfer(fair_matrix):
    """mean_i F[i, i] - F[T-1, i]; NaN without a diagonal."""
    return _bwt(fair_matrix, fairness=True)


def summarize(acc_matrix, bal_acc_matrix, fair_matrix, dp_matrix, method_name,
              eo_true_matrix=None, worst_group_matrix=None):
    """Print one line per method; EO and worst-group beside AccParity expose a gap closed by collapse."""
    T = acc_matrix.shape[0]
    final_bal_acc = np.nanmean(bal_acc_matrix[T-1, :T])
    final_fair = np.nanmean(fair_matrix[T-1, :T])
    final_dp = np.nanmean(dp_matrix[T-1, :T])
    # n/a: the metric is undefined without a diagonal, which differs from a value that came out NaN.
    def _signed(x):
        return "    n/a" if np.isnan(x) else f"{x:+.3f}"

    bwt = backward_transfer(bal_acc_matrix)
    f_bwt = fairness_backward_transfer(fair_matrix)
    line = (f"  {method_name:30s}  bal={final_bal_acc:.3f}  AccParity={final_fair:.3f}"
            f"  TopRate={final_dp:.3f}  BWT={_signed(bwt)}  F-BWT={_signed(f_bwt)}")
    if eo_true_matrix is not None:
        line += f"  EO={np.nanmean(eo_true_matrix[T-1, :T]):.3f}"
    if worst_group_matrix is not None:
        line += f"  worst={np.nanmean(worst_group_matrix[T-1, :T]):.3f}"
    print(line)
