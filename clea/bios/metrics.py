"""Bias in Bios accuracy, fairness (lower is fairer) and continual-learning metrics.
Groups under MIN_GROUP_SIZE are excluded from every fairness metric."""
# Divergence: EO/TPR gaps here are RMS one-vs-rest (min group 20), Spurious Shift's are binary
# max-gaps (min group 100); same names, different formulas, so mirror any fix in both files.

import numpy as np
from sklearn.metrics import recall_score
from clea import metrics
from clea.aggregation import backward_transfer
from clea.metrics import task_accuracy  # noqa: F401  re-exported

MIN_GROUP_SIZE: int = 20


def accuracy_parity_gap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    min_group_size: int = MIN_GROUP_SIZE,
) -> float:
    """Max − min per-group macro-recall over the classes present in y_true."""
    labels = np.unique(y_true).tolist()
    groups = np.unique(sensitive)
    accs = []
    for g in groups:
        mask = sensitive == g
        if mask.sum() >= min_group_size:
            accs.append(recall_score(
                y_true[mask], y_pred[mask],
                labels=labels, average="macro", zero_division=0,
            ))
    # Under two groups the gap is undefined; 0.0 would read as perfect fairness.
    return float(max(accs) - min(accs)) if len(accs) >= 2 else float("nan")


def _rate_gaps(y_true, y_pred, sensitive, positive: bool, min_group_size: int) -> list[float]:
    """Per class p, rate_g0 − rate_g1 of predicting p among y == p (positive) or y != p, for the first two
    groups; classes where either group is under min_group_size are skipped."""
    g0, g1 = np.unique(sensitive)[:2]
    gaps = []
    for p in np.unique(y_true):
        cell = (y_true == p) if positive else (y_true != p)
        m0, m1 = cell & (sensitive == g0), cell & (sensitive == g1)
        if m0.sum() >= min_group_size and m1.sum() >= min_group_size:
            gaps.append(float((y_pred[m0] == p).mean() - (y_pred[m1] == p).mean()))
    return gaps


def _rms(gaps) -> float:
    return float(np.sqrt(np.mean(np.square(gaps))))


def equalized_odds_gap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    min_group_size: int = MIN_GROUP_SIZE,
) -> float:
    """max(RMS TPR gap, RMS FPR gap) over classes, one-vs-rest (Hardt et al. 2016); ≥ the TPR gap."""
    if len(np.unique(sensitive)) < 2:
        return float("nan")
    tpr_gaps = _rate_gaps(y_true, y_pred, sensitive, True, min_group_size)
    fpr_gaps = _rate_gaps(y_true, y_pred, sensitive, False, min_group_size)
    if not tpr_gaps and not fpr_gaps:
        return float("nan")      # no class had both groups measurable
    return max(_rms(tpr_gaps) if tpr_gaps else 0.0, _rms(fpr_gaps) if fpr_gaps else 0.0)


def per_group_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    min_group_size: int = MIN_GROUP_SIZE,
) -> dict:
    return metrics.per_group_accuracy(y_true, y_pred, sensitive, min_group_size)



def worst_group_balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    min_group_size: int = MIN_GROUP_SIZE,
) -> float:
    """Min over groups of balanced accuracy (higher is better); NaN if no group clears min_group_size."""
    pg = per_group_accuracy(y_true, y_pred, sensitive, min_group_size)
    return float(min(pg.values())) if pg else float("nan")


def demographic_parity_gap(
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    min_group_size: int = MIN_GROUP_SIZE,
) -> float:
    """Σ_p |P(ŷ=p | g=0) − P(ŷ=p | g=1)|; FaIRL (Zhao et al., AAAI 2023)."""
    groups = np.unique(sensitive)
    eligible = [g for g in groups if (sensitive == g).sum() >= min_group_size]
    if len(eligible) < 2:
        return float("nan")      # undefined, not "perfectly fair"

    dp = 0.0
    for p in np.unique(y_pred):
        rates = [float((y_pred[sensitive == g] == p).mean()) for g in eligible]
        dp += max(rates) - min(rates)
    return float(dp)


def tpr_gap_rms(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    min_group_size: int = MIN_GROUP_SIZE,
) -> float:
    """sqrt(mean_p (TPR_{p,g0} − TPR_{p,g1})²) over professions with both groups measurable;
    De-Arteaga et al. 2019."""
    if len(np.unique(sensitive)) < 2:
        return float("nan")
    gaps = _rate_gaps(y_true, y_pred, sensitive, True, min_group_size)
    return _rms(gaps) if gaps else float("nan")  # NaN: no profession had both groups measurable


SUMMARY_HEADER = (f"  {'Method':30s}  {'BalAcc':>7}  {'WrstGrp':>7}  {'TPR':>6}  "
                  f"{'EO':>6}  {'DP':>6}  {'AccPar':>6}  {'BWT':>7}  {'F-BWT':>7}")


def summarize(acc_matrix: np.ndarray, bal_acc_matrix: np.ndarray,
              worst_group_matrix: np.ndarray, tpr_matrix: np.ndarray,
              eo_matrix: np.ndarray, dp_matrix: np.ndarray,
              acc_parity_matrix: np.ndarray, method_name: str):
    T = acc_matrix.shape[0]
    final_bal_acc = np.nanmean(bal_acc_matrix[T - 1, :T])
    final_worst   = np.nanmean(worst_group_matrix[T - 1, :T])
    final_tpr     = np.nanmean(tpr_matrix[T - 1, :T])
    final_eo      = np.nanmean(eo_matrix[T - 1, :T])
    final_dp      = np.nanmean(dp_matrix[T - 1, :T])
    final_accpar  = np.nanmean(acc_parity_matrix[T - 1, :T])
    bwt           = backward_transfer(bal_acc_matrix)
    # Same matrix and function as aggregate.py (eo), so stdout and the tracked CSV agree.
    f_bwt         = backward_transfer(eo_matrix, fairness=True)
    print(f"  {method_name:30s}  {final_bal_acc:7.3f}  {final_worst:7.3f}  "
          f"{final_tpr:6.3f}  {final_eo:6.3f}  {final_dp:6.3f}  "
          f"{final_accpar:6.3f}  {bwt:+7.3f}  {f_bwt:+7.3f}")


def group_loss_disparity(losses, sensitive, min_group_size: int = MIN_GROUP_SIZE) -> float:
    return metrics.group_loss_disparity(losses, sensitive, min_group_size)


def conditional_group_loss_disparity(losses, y_true, sensitive,
                                     min_group_size: int = MIN_GROUP_SIZE) -> float:
    return metrics.conditional_group_loss_disparity(losses, y_true, sensitive, min_group_size)
