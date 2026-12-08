"""FSW at its own paper's fixed hyperparameters: a fairness-to-the-baseline control, not a competitive comparison.

    python evaluation/fsw_reference.py
"""

from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import csv_text, read_csv, rel, write
from clea.paths import SPURIOUS_AGG, SPURIOUS_DIAG

OUT = SPURIOUS_DIAG / "fsw_reference_summary.csv"
REF_ALPHA, REF_LAMBDA, REF_TAU = 0.002, 0.5, 2.0  # the reference paper's reported setting, not ours


def run_seed(seed: int) -> dict[str, float]:
    """Final-row means of FSW's [T, T] BalAcc, AccParity, EO and WorstGroup matrices on one seed."""
    from sklearn.metrics import balanced_accuracy_score
    from clea.spurious import runctx
    from clea.spurious.config import DEVICE, SPURIOUS_N_TASKS as T
    from clea.spurious.data import get_spurious_tasks
    from clea.spurious.fsw import FSW
    from clea.spurious.metrics import accuracy_parity_gap, equalized_odds_gap, per_group_accuracy

    metrics = {"BalAcc": lambda y, p, s: balanced_accuracy_score(y, p), "AccParity": accuracy_parity_gap,
               "EO": equalized_odds_gap,
               "WorstGroup": lambda y, p, s: min((v for v in per_group_accuracy(y, p, s).values() if v == v),
                                                 default=np.nan)}
    runctx.apply_seed(seed)
    tasks, _ = get_spurious_tasks(seed=runctx.data_seed(seed))
    model = FSW(tasks[0]["X_train"].shape[1], device=DEVICE, alpha=REF_ALPHA, lmbd=REF_LAMBDA, tau=REF_TAU)
    mats = {k: np.full((T, T), np.nan) for k in metrics}
    for t, task in enumerate(tasks[:T]):
        model.train_task(task["X_train"], task["y_train"], task["s_train"])
        model.remember(task["X_train"], task["y_train"], task["s_train"])
        preds = [model.predict(tasks[e]["X_test"]) for e in range(t + 1)]
        for (k, f), e in itertools.product(metrics.items(), range(t + 1)):
            mats[k][t, e] = f(tasks[e]["y_test"], preds[e], tasks[e]["s_test"])
    return {k: float(np.nanmean(m[T - 1, :T])) for k, m in mats.items()}


def main() -> int:
    seeds = range(int(read_csv(SPURIOUS_AGG / "results_summary.csv")[0]["n_seeds"]))
    per_seed = [run_seed(s) for s in seeds]
    row = {"protocol": "fixed_reference", "alpha": REF_ALPHA, "lambda": REF_LAMBDA, "tau": REF_TAU,
           "n_seeds": len(seeds)}
    for k in per_seed[0]:
        vals = [r[k] for r in per_seed]
        row |= {f"{k}_mean": f"{np.mean(vals):.4f}", f"{k}_std": f"{np.std(vals, ddof=1):.4f}"}
    write({OUT: csv_text([row])}, overwrite=True)  # substudies.py --run refreshes a stale copy
    print(f"Wrote {rel(OUT)} ({len(seeds)} seeds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
