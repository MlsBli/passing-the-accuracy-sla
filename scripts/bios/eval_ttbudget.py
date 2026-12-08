"""eval_ttbudget.py — how many labeled test-stream examples repair a collapsed deployed head? Test sets split
50/50 into repair and eval pools; budgets are nested draws, B=0 is the deployed head, the largest equals the replay buffer.
    python scripts/bios/eval_ttbudget.py [--seed N] | --aggregate --seeds 0 1 2 ...
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea.bios import config
from train import OUT, DATA_SEED, load_run
from retune_head import batched, extract_features, _inv_freq_weights, score, METRIC_KEYS

FIELDS = ["seed", "method", "budget", "n_classes_covered"] + list(METRIC_KEYS)


def _budget_grid(n_done: int) -> list[int]:
    """Nested budgets, ending at the replay-buffer size for direct comparison."""
    return sorted({0, 25, 50, 100, 250, 500, 1000, 2000, config.MEMORY_SIZE_PER_TASK * n_done})


def _deployed_preds(model, feats: np.ndarray) -> np.ndarray:
    """feats: [n, D] -> labels [n] from the model's own head; equals a full forward."""
    # Heads: BertMLP .head after .encode(); _FAIRLNet .classifier after the L2-normalized .encode(); MLP .net[-1] after .net[:-1].
    head = model.head if hasattr(model, "head") else model.classifier if hasattr(model, "classifier") else model.net[-1]
    return batched(lambda f: head(f).argmax(dim=1), model, feats)


def _summary_row(method, budget, group):
    """Across-seed mean and population std of each metric."""
    row = {"method": method, "budget": budget, "n_seeds": len(group)}
    for key in METRIC_KEYS:
        vals = np.array([float(g[key]) for g in group], dtype=float)
        row[f"{key}_mean"] = f"{vals.mean():.6g}"
        row[f"{key}_std"]  = f"{vals.std(ddof=0):.6g}"
    return row


def aggregate(seeds: list[int]) -> int:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for seed in seeds:
        with open(os.path.join(paths.BIOS_RUNS, f"seed{seed}", "ttbudget.csv"), newline="") as fh:
            for r in csv.DictReader(fh):
                grouped.setdefault((r["method"], r["budget"]), []).append(r)
    out_fields = ["method", "budget", "n_seeds"] + [f"{key}_{stat}" for key in METRIC_KEYS for stat in ("mean", "std")]

    with open(paths.BIOS_AGG / "ttbudget_summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields)
        writer.writeheader()
        for (method, budget) in sorted(grouped, key=lambda kv: (kv[0], int(kv[1]))):
            writer.writerow(_summary_row(method, budget, grouped[(method, budget)]))
    print(f"Wrote ttbudget_summary.csv ({len(grouped)} method x budget cells)")
    return 0


def _repair_and_eval(tasks, n_done, X_test_key):
    """(pooled repair (X, y, s), per-task eval indices); repair is shuffled once so each budget is a prefix."""
    rng = np.random.RandomState(DATA_SEED)
    repair_idx, eval_idx = [], []
    for e in range(n_done):
        perm = rng.permutation(len(tasks[e]["y_test"]))
        cut = len(perm) // 2
        repair_idx.append(perm[:cut])
        eval_idx.append(perm[cut:])
    repair_X = np.concatenate([tasks[e][X_test_key][repair_idx[e]] for e in range(n_done)])
    repair_y = np.concatenate([tasks[e]["y_test"][repair_idx[e]] for e in range(n_done)])
    repair_s = np.concatenate([tasks[e]["s_test"][repair_idx[e]] for e in range(n_done)])
    order = np.random.RandomState(DATA_SEED + 1).permutation(len(repair_X))
    return (repair_X[order], repair_y[order], repair_s[order]), eval_idx


def _budget_scores(model, B, repair_feats, repair_y, eval_feats, eval_y, eval_s):
    """(per-task score() list, classes covered); None when B rows cover <2 classes. B=0 is the deployed head."""
    if B == 0:
        per_task = [score(y, _deployed_preds(model, f), s)
                    for f, y, s in zip(eval_feats, eval_y, eval_s)]
        return per_task, len(np.unique(np.concatenate(eval_y)))
    fit_X, fit_y = repair_feats[:B], repair_y[:B]
    covered = len(np.unique(fit_y))
    if covered < 2:
        return None, covered
    head = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    head.fit(fit_X, fit_y, sample_weight=_inv_freq_weights(fit_y))
    return [score(y, head.predict(f), s) for f, y, s in zip(eval_feats, eval_y, eval_s)], covered


def _method_rows(m_name, model, repair, eval_idx, tasks, n_done, budgets, bert_mode):
    """Mean over tasks of each metric, per budget."""
    X_test_key = "token_ids_test" if bert_mode else "X_test"
    repair_X, repair_y, _ = repair
    # Extracted once per method; every budget reuses these.
    repair_feats = extract_features(model, repair_X)
    eval_feats = [extract_features(model, tasks[e][X_test_key][eval_idx[e]]) for e in range(n_done)]
    eval_y = [tasks[e]["y_test"][eval_idx[e]] for e in range(n_done)]
    eval_s = [tasks[e]["s_test"][eval_idx[e]] for e in range(n_done)]
    rows = []
    for B in budgets:
        per_task, covered = _budget_scores(model, B, repair_feats, repair_y,
                                           eval_feats, eval_y, eval_s)
        if per_task is None:
            print(f"    B={B}: only {covered} class in the draw — skipped")
            continue
        row = {"seed": str(DATA_SEED), "method": m_name, "budget": B, "n_classes_covered": covered}
        row.update({key: f"{float(np.mean([p[key] for p in per_task])):.6g}" for key in METRIC_KEYS})
        rows.append(row)
        print(f"    B={B:>5}  classes={covered:>2}  "
              f"bal_acc={row['bal_acc']}  acc_parity={row['acc_parity']}")
    return rows


def main() -> int:
    if "--aggregate" in sys.argv:
        return aggregate([int(a) for a in sys.argv[sys.argv.index("--seeds") + 1:]])
    tasks, bert_mode, n_done, method_objs = load_run()

    repair, eval_idx = _repair_and_eval(tasks, n_done, "token_ids_test" if bert_mode else "X_test")
    budgets = _budget_grid(n_done)
    print(f"Repair pool: {len(repair[0])} samples.  Budgets: {budgets}\n")

    out_rows = []
    for m_name, m_obj in method_objs.items():
        print(f"  {m_name}...")
        out_rows += _method_rows(m_name, m_obj.model, repair, eval_idx, tasks, n_done,
                                 budgets, bert_mode)

    path = os.path.join(OUT, "ttbudget.csv")
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\nResults saved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
