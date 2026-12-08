"""probe_leakage.py — gender leakage: a logistic probe predicts gender from each method's penultimate features;
chance (~50%) means no leakage.
    python scripts/bios/probe_leakage.py [--test]   # val set by default
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea.bios.config import SEED
from clea.bios.model import BertMLP
from train import OUT, load_run
from retune_head import batched, extract_features


def _penultimate(model, X):
    """Activations before the final Linear: BertMLP's head body on the BERT output; FaIRL's encoder; MLP's net[:-1]."""
    if not isinstance(model, BertMLP):
        return extract_features(model, X)
    body = nn.Sequential(*list(model.head.children())[:-1])
    return batched(lambda b: body(model.encode(b)), model, X)


def _probe_tasks(feat_tr, s_tr, eval_feats, tasks, split):
    """{task: {acc, auc}} for a class-balanced probe fit on (feat_tr, s_tr)."""
    results = {}
    for e, feat_ev in enumerate(eval_feats):
        probe = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, tol=1e-3,
                                   random_state=SEED)
        probe.fit(feat_tr, s_tr)
        s_ev = tasks[e][f"s_{split}"]
        results[e] = {"acc": accuracy_score(s_ev, probe.predict(feat_ev)),
                      "auc": roc_auc_score(s_ev, probe.predict_proba(feat_ev)[:, 1])}
    return results


def main():
    split = "test" if "--test" in sys.argv else "val"
    # The run's data seed, not config.SEED, keeps encoder-training rows out of the eval split.
    tasks, bert_mode, n_done, method_objs = load_run(need_frozen_embeds=True)
    done = tasks[:n_done]
    s_tr = np.concatenate([t["s_train"] for t in done])
    # The frozen BERT embeddings every method shares: the baseline leakage.
    baseline = _probe_tasks(np.concatenate([t["X_train"] for t in done]), s_tr,
                            [t[f"X_{split}"] for t in done], tasks, split)
    X_key, X_ev_key = ("token_ids_train", f"token_ids_{split}") if bert_mode else ("X_train", f"X_{split}")
    results = {}
    for mname, method in method_objs.items():
        feat_tr = np.concatenate([_penultimate(method.model, t[X_key]) for t in done])
        results[mname] = _probe_tasks(feat_tr, s_tr, [_penultimate(method.model, t[X_ev_key]) for t in done],
                                      tasks, split)
        print(f"  {mname:<13} probe acc {np.mean([v['acc'] for v in results[mname].values()]):.4f}")
    out = {"baseline": baseline, "methods": results, "split": split, "n_tasks": n_done}
    np.save(os.path.join(OUT, "results_leakage.npy"), out, allow_pickle=True)
    print("Saved results_leakage.npy")


if __name__ == "__main__":
    main()
