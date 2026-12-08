"""eval_readouts.py — kNN readout (k=10) fit on the same all_X_val reference as retune_head.py --shared-reference,
so with the data fixed only the readout varies. Writes results_knn_shared.npz.
"""

import os

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from train import OUT, METHODS, N_TASKS, DATA_SEED, load_run
from retune_head import extract_features, score, METRIC_KEYS

K = 10


def _class_balanced_subsample(y: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """kNN has no sample weights, so the reference set is balanced to the rarest class's count."""
    classes, counts = np.unique(y, return_counts=True)
    n_per = int(counts.min())
    keep = []
    for c in classes:
        idx = np.flatnonzero(y == c)
        keep.append(rng.choice(idx, n_per, replace=False) if len(idx) > n_per else idx)
    out = np.concatenate(keep)
    rng.shuffle(out)
    return out


def main():
    tasks, bert_mode, n_done, method_objs = load_run()
    # The identical reference set retune_head.py --shared-reference fits on.
    all_X_val = np.concatenate([t["token_ids_val" if bert_mode else "X_val"] for t in tasks[:n_done]])
    all_y_val = np.concatenate([t["y_val"] for t in tasks[:n_done]])
    keep = _class_balanced_subsample(all_y_val, np.random.RandomState(DATA_SEED))
    ref_X, ref_y = all_X_val[keep], all_y_val[keep]

    mats = {key: {m: np.full((N_TASKS, N_TASKS), np.nan) for m in METHODS} for key in METRIC_KEYS}
    for m_name, m_obj in method_objs.items():
        knn = KNeighborsClassifier(n_neighbors=min(K, len(ref_X)))
        knn.fit(extract_features(m_obj.model, ref_X), ref_y)
        for e, task in enumerate(tasks[:n_done]):
            feats = extract_features(m_obj.model, task["token_ids_test" if bert_mode else "X_test"])
            scores = score(task["y_test"], knn.predict(feats), task["s_test"])
            for key in METRIC_KEYS:
                mats[key][m_name][n_done - 1, e] = scores[key]
        print(f"  {m_name:<13} kNN bal_acc {np.nanmean(mats['bal_acc'][m_name][n_done - 1, :n_done]):.3f}")

    path = os.path.join(OUT, "results_knn_shared.npz")
    np.savez(path, methods=METHODS, states=[t["state"] for t in tasks], **mats)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
