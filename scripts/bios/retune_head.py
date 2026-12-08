"""retune_head.py — post-hoc logistic head refit on frozen encoder features: vanilla (inverse class frequency)
and fair (Kamiran-Calders) heads, separating encoder forgetting from head recency bias.
    python scripts/bios/retune_head.py [--shared-reference]   # retained data, or shared validation (results_probe_shared*)
"""

import itertools
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea.bios.model import _x_tensor
from clea.bios.metrics import (task_accuracy, accuracy_parity_gap, demographic_parity_gap,
                     equalized_odds_gap, tpr_gap_rms, worst_group_balanced_accuracy)
from clea.bios import config
from clea.bios.config import DEVICE
from train import OUT, METHODS, N_TASKS, DATA_SEED, load_run

EVAL_BATCH = int(os.environ.get("CLFAIR_EVAL_BATCH", "256"))  # throughput only


def batched(fn, model, X):
    """fn over X [N, ...] in EVAL_BATCH chunks with model in eval mode, as one array [N, ...]."""
    model.eval()
    X_t = _x_tensor(X)
    with torch.no_grad():
        return np.concatenate([fn(X_t[i:i + EVAL_BATCH].to(DEVICE)).cpu().numpy()
                               for i in range(0, len(X_t), EVAL_BATCH)])


def extract_features(model, X):
    """[N, D] features the head consumes: encode() (BERT, or FaIRL's L2-normalized encoder), else MLP's net[:-1]."""
    return batched(model.encode if hasattr(model, "encode") else model.net[:-1], model, X)


def _inv_freq_weights(*cols: np.ndarray) -> np.ndarray:
    """Per-sample weights 1/cell_frequency, mean-normalized: columns (y) give class_weight='balanced',
    (y, s) give Kamiran-Calders reweighing.
    """
    keys = np.stack(cols, axis=1)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv.ravel()]
    return w * (len(w) / w.sum())


METRIC_KEYS = ("acc", "bal_acc", "eo", "dp", "tpr", "acc_parity", "worst_group")


def score(y, preds, s) -> dict:
    """METRIC_KEYS of preds against (y, s)."""
    return {
        "acc":         task_accuracy(y, preds),
        "bal_acc":     balanced_accuracy_score(y, preds),
        "eo":          equalized_odds_gap(y, preds, s),
        "dp":          demographic_parity_gap(preds, s),
        "tpr":         tpr_gap_rms(y, preds, s),
        "acc_parity":  accuracy_parity_gap(y, preds, s),
        "worst_group": worst_group_balanced_accuracy(y, preds, s),
    }


def _fit_and_score(feats_mem, y_mem, s_mem, test_feats, y_tests, s_tests):
    """Fit both heads on one method's features and score every eval task."""
    head_weights = {
        "vanilla": _inv_freq_weights(y_mem),
        "fair":    _inv_freq_weights(y_mem, s_mem),
    }
    out = {}
    for variant, weights in head_weights.items():
        head = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        head.fit(feats_mem, y_mem, sample_weight=weights)
        scores = [score(y_test, head.predict(feats), s_test)
                  for feats, y_test, s_test in zip(test_feats, y_tests, s_tests)]
        out[variant] = {k: [sc[k] for sc in scores] for k in METRIC_KEYS}
    return out


def _head_pools(tasks, n_done, bert_mode):
    """Every completed task's training rows and its validation rows, each as (X, y, s)."""
    def cat(key):
        return np.concatenate([t[key] for t in tasks[:n_done]])
    return ((cat("token_ids_train" if bert_mode else "X_train"), cat("y_train"), cat("s_train")),
            (cat("token_ids_val" if bert_mode else "X_val"), cat("y_val"), cat("s_val")))


def _retained_data(method_obj, train_pool, n_done):
    """Episodic memory, or a memory-sized training subsample for memory-less methods."""
    if hasattr(method_obj, 'memory') and method_obj.memory.total_size() > 0:
        mem = method_obj.memory
        return (torch.cat(mem.X_buf).cpu().numpy(), torch.cat(mem.y_buf).cpu().numpy(),
                torch.cat(mem.s_buf).cpu().numpy())
    X, y, s = train_pool
    n_mem = config.MEMORY_SIZE_PER_TASK * n_done
    if len(X) <= n_mem:
        return X, y, s
    # Seeded so the memory-less methods' probe numbers reproduce.
    idx = np.random.RandomState(DATA_SEED).choice(len(X), n_mem, replace=False)
    return X[idx], y[idx], s[idx]


def _save_variants(mats, tasks, shared_reference):
    """Each head variant's matrices, in the schema plot_pareto.py / plot_results.py expect."""
    task_names = [t["state"] for t in tasks]
    prefix = "results_probe_shared" if shared_reference else "results_retune"
    for variant in ("vanilla", "fair"):
        path = os.path.join(OUT, f"{prefix}.npz" if variant == "vanilla" else f"{prefix}_fair.npz")
        np.savez(path, **mats[variant], methods=METHODS, states=task_names)
        print(f"\nResults saved to {path}")


def _extract_all(method_objs, train_pool, val_pool, shared_reference, tasks, n_done, bert_mode):
    """{method: (head features, y, s, [test features per task])}, extracted one method at a time
    (concurrent BERT passes multiply activation memory)."""
    X_test_key = "token_ids_test" if bert_mode else "X_test"
    payloads = {}
    for m_name, m_obj in method_objs.items():
        X, y, s = val_pool if shared_reference else _retained_data(m_obj, train_pool, n_done)
        payloads[m_name] = (extract_features(m_obj.model, X), y, s,
                            [extract_features(m_obj.model, tasks[e][X_test_key]) for e in range(n_done)])
    return payloads


def _score_heads(mats, t_idx, payloads, tasks, n_done):
    """Fit both heads on every payload and write their scores into row t_idx of mats."""
    y_tests = [tasks[e]["y_test"] for e in range(n_done)]
    s_tests = [tasks[e]["s_test"] for e in range(n_done)]
    for m_name, payload in payloads.items():
        res = _fit_and_score(*payload, y_tests, s_tests)
        for variant, key in itertools.product(res, METRIC_KEYS):
            mats[variant][key][m_name][t_idx, :n_done] = res[variant][key]
        print(f"  {m_name:<13} vanilla bal_acc {np.nanmean(res['vanilla']['bal_acc']):.3f}")


def run():
    tasks, bert_mode, n_done, method_objs = load_run()
    shared_reference = "--shared-reference" in sys.argv
    train_pool, val_pool = _head_pools(tasks, n_done, bert_mode)
    mats = {v: {k: {m: np.full((N_TASKS, N_TASKS), np.nan) for m in METHODS}
                for k in METRIC_KEYS}
            for v in ("vanilla", "fair")}
    t_idx = n_done - 1

    payloads = _extract_all(method_objs, train_pool, val_pool, shared_reference, tasks, n_done, bert_mode)
    _score_heads(mats, t_idx, payloads, tasks, n_done)

    _save_variants(mats, tasks, shared_reference)


if __name__ == "__main__":
    run()
