"""eval_ncm.py — nearest-class-mean readout: each test row goes to its nearest class centroid, bypassing the head,
to separate head recency bias from encoder forgetting. Writes results_ncm.npy and results_ncm_full.npz.
"""

import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea.bios.config import N_CLASSES
from train import OUT, METHODS, N_TASKS, load_run
from retune_head import extract_features, score, METRIC_KEYS


def _compute_centroids(model, tasks, n_done, bert_mode):
    """Per-class mean features over all training data seen so far."""
    class_feats = defaultdict(list)
    for task in tasks[:n_done]:
        y, feats = task["y_train"], extract_features(model, task["token_ids_train" if bert_mode else "X_train"])
        for c in np.unique(y):
            class_feats[int(c)].append(feats[y == c])
    return {c: np.concatenate(f).mean(axis=0) for c, f in class_feats.items()}


def _ncm_predict(feats_test, centroids):
    classes = [c for c in range(N_CLASSES) if c in centroids]
    centroid_mat = np.stack([centroids[c] for c in classes])                            # [K, D]
    dists = np.linalg.norm(feats_test[:, None, :] - centroid_mat[None, :, :], axis=-1)  # [N, K]
    return np.array([classes[i] for i in dists.argmin(axis=1)])


def _ncm_method(mname, model, tasks, n_done, bert_mode, mats):
    """Fills row n_done-1 of mats; returns the per-task balanced accuracies."""
    centroids = _compute_centroids(model, tasks, n_done, bert_mode)
    bal = []
    for e_idx, task in enumerate(tasks[:n_done]):
        feats = extract_features(model, task["token_ids_test" if bert_mode else "X_test"])
        scores = score(task["y_test"], _ncm_predict(feats, centroids), task["s_test"])
        for key in METRIC_KEYS:
            mats[key][mname][n_done - 1, e_idx] = scores[key]
        bal.append(float(scores["bal_acc"]))
    print(f"  {mname:<13} NCM bal_acc {np.mean(bal):.4f} over {n_done} tasks")
    return np.array(bal)


def main():
    tasks, bert_mode, n_done, method_objs = load_run()

    mats = {key: {m: np.full((N_TASKS, N_TASKS), np.nan) for m in METHODS} for key in METRIC_KEYS}
    ncm_results = {m: _ncm_method(m, obj.model, tasks, n_done, bert_mode, mats) for m, obj in method_objs.items()}
    np.save(os.path.join(OUT, "results_ncm.npy"), ncm_results, allow_pickle=True)
    np.savez(os.path.join(OUT, "results_ncm_full.npz"), **mats, methods=METHODS, states=[t["state"] for t in tasks])
    print("Saved results_ncm.npy + results_ncm_full.npz")


if __name__ == "__main__":
    main()
