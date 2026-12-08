"""Per-seed Spurious runs (runs/seed*/results*.npz) into results_agg.npz and results_summary.csv; BWT per seed, then averaged.

    python evaluation/spurious/aggregate.py [--seeds 0 1 2] [--ablations | --tradeoff | --sync-test-view]
"""

from __future__ import annotations

import csv
import os
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import aggregation, paths
from clea.aggregation import backward_transfer, requested_seeds, sample_std

# 'eo' is the paper's accuracy-parity gap, 'eo_true' textbook EO; ablation runs record only the first three.
METRIC_KEYS = {"bal_acc": "BalAcc", "eo": "AccParity", "dp": "TopRate", "eo_true": "EO",
               "worst_group": "WorstGroup", "loss_gap": "LossGap", "loss_gap_cond": "LossGapCond"}
TRADEOFF_METRICS = ("bal", "acc_parity", "eo", "worst")
REFERENCES = {"fair_gem": "agem", "fair_derpp": "der_pp"}


def _seed_of(seed_dir: str) -> int:
    return int(os.path.basename(seed_dir).removeprefix("seed"))


def _write_csv(name: str, fields: list[str], rows: list[dict]) -> None:
    with open(paths.SPURIOUS_AGG / name, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate_tradeoff(requested: list[int] | None) -> int:
    """tradeoff_curves_agg.csv: each (method, scale) arm's across-seed mean and sample std."""
    by_arm, grid, seeds = {}, None, []
    for seed_dir in aggregation.seed_dirs(paths.SPURIOUS_RUNS, requested):
        path = os.path.join(seed_dir, "tradeoff_curves.csv")
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        arms = [(row["method"], float(row["scale"])) for row in rows]
        if len(set(arms)) != len(arms) or grid not in (None, set(arms)):
            raise SystemExit(f"{path}: duplicate or inconsistent method/scale grid")
        grid = set(arms)
        seeds.append(_seed_of(seed_dir))
        for arm, row in zip(arms, rows):
            by_arm.setdefault(arm, []).append(row)
    stats = lambda vals: (f"{np.mean(vals):.4f}", f"{sample_std(vals):.4f}")
    rows = [{"method": m, "scale": s, "n": len(arm_rows), "seeds": " ".join(map(str, seeds)),
             **{f"{k}_{part}": v for k in TRADEOFF_METRICS
                for part, v in zip(("mean", "std"), stats([float(r[k]) for r in arm_rows]))}}
            for (m, s), arm_rows in sorted(by_arm.items())]
    _write_csv("tradeoff_curves_agg.csv", list(rows[0]), rows)
    print(f"Wrote tradeoff_curves_agg.csv from seeds {seeds}")
    return 0


def _final_row_mean(matrix: np.ndarray) -> float:
    """Mean over the tasks evaluated after the last task: the headline number."""
    T = matrix.shape[0]
    return float(np.nanmean(matrix[T - 1, :T]))


def _write_runtime_summary(loaded, methods, seeds) -> None:
    """runtime_summary.csv: mean and population sd over seeds of total seconds, and of each projection
    method's ratio to its replay backbone."""
    totals = {m: np.array([np.nansum(data["runtime"].item()[m]) for data in loaded]) for m in methods}
    rows = []
    for m in methods:
        ref = REFERENCES.get(m, "")
        ratios = totals[m] / totals[ref] if ref else None
        rows.append({"method": m, "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds)),
                     "total_seconds_mean": f"{np.mean(totals[m]):.3f}",
                     "total_seconds_std": f"{np.std(totals[m]):.3f}", "reference": ref,
                     "overhead_ratio_mean": "" if ratios is None else f"{np.mean(ratios):.4f}",
                     "overhead_ratio_std": "" if ratios is None else f"{np.std(ratios):.4f}"})
    _write_csv("runtime_summary.csv", list(rows[0]), rows)
    print("Wrote runtime_summary.csv")


def _nan_mean_std(stack):
    """Per-cell mean and sample std over seeds of an [S, T, T] stack; the NaN upper triangle stays NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(stack, axis=0), np.nanstd(stack, axis=0, ddof=1)


def _write_summary_csv(path, methods, n_seeds, columns, summary):
    """One row per method: n_seeds, then each column's _mean and _std to 4 decimals."""
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["method", "n_seeds"] + [c for col in columns for c in (f"{col}_mean", f"{col}_std")])
        for m in methods:
            writer.writerow([m, n_seeds] + [f"{v:.4f}" for col in columns for v in summary[m][col]])


def _across_seeds(values) -> tuple[float, float]:
    return float(np.mean(values)), sample_std(values)


def aggregate(filename: str, out_npz: str, out_csv: str, requested: list[int] | None) -> int:
    """<stem>_agg.npz ('<key>__<m>__mean'/'__std' [T, T], '__per_seed' [S, T, T]) and the summary CSV of
    each final-row mean and BWT across seeds; results.npz also writes runtime_summary.csv."""
    seed_dirs = aggregation.seed_dirs(paths.SPURIOUS_RUNS, requested)
    loaded = [np.load(os.path.join(d, filename), allow_pickle=True) for d in seed_dirs]
    methods, states = [str(m) for m in loaded[0]["methods"]], [str(s) for s in loaded[0]["states"]]
    seeds = [int(data["seed"]) if "seed" in data.files else _seed_of(d) for d, data in zip(seed_dirs, loaded)]
    print(f"Aggregating {filename} over {len(loaded)} seeds: {seeds}")

    agg, mean_metrics, summary = {}, {}, {m: {} for m in methods}
    keys = [k for k in METRIC_KEYS if k in loaded[0].files]
    for key in keys:
        mean_metrics[key] = {}
        for m in methods:
            stack = np.stack([data[key].item()[m] for data in loaded])  # [S, T, T]
            agg[f"{key}__{m}__mean"], agg[f"{key}__{m}__std"] = _nan_mean_std(stack)
            agg[f"{key}__{m}__per_seed"] = stack  # cells of one run are correlated, so spreads are taken per seed
            mean_metrics[key][m] = agg[f"{key}__{m}__mean"]
            summary[m][METRIC_KEYS[key]] = _across_seeds([_final_row_mean(s) for s in stack])
    for m in methods:
        summary[m]["Acc-BWT"] = _across_seeds([backward_transfer(d["bal_acc"].item()[m]) for d in loaded])
        summary[m]["F-BWT"] = _across_seeds([backward_transfer(d["eo"].item()[m], fairness=True) for d in loaded])

    np.savez(out_npz, seeds=np.array(seeds), methods=methods, states=states, **mean_metrics, **agg)
    columns = ["BalAcc", "Acc-BWT", "AccParity", "TopRate", "F-BWT"] + [
        METRIC_KEYS[k] for k in keys if k in ("eo_true", "worst_group")]
    _write_summary_csv(out_csv, methods, len(loaded), columns, summary)
    if filename == "results.npz":
        _write_runtime_summary(loaded, methods, seeds)
    print(f"\n{'Method':<16}" + "".join(f"{c:>18}" for c in columns))
    for m in methods:
        print(f"{m:<16}" + "".join(f"{summary[m][c][0]:>11.3f} ±{summary[m][c][1]:<5.3f}" for c in columns))
    print(f"\nWrote {out_npz} and {out_csv}")
    return 0


def _final_row_only(M):
    """M as floats with every row but the last (axis -2) set to NaN."""
    M = np.asarray(M, dtype=float)
    V = np.full_like(M, np.nan)
    V[..., -1, :] = M[..., -1, :]
    return V


def sync_test_view() -> int:
    """results_test_* derived from results_agg, so the redundant final-row view cannot drift."""
    source = np.load(paths.SPURIOUS_AGG / "results_agg.npz", allow_pickle=True)
    methods = [str(m) for m in source["methods"]]
    out = {"seeds": source["seeds"], "methods": source["methods"], "states": source["states"]}
    summary = {m: {} for m in methods}
    keys = [k for k in METRIC_KEYS if k in source.files]
    for key in keys:
        means = {}
        for m in methods:
            stack = np.asarray(source[f"{key}__{m}__per_seed"], dtype=float)  # [S, T, T]
            means[m] = out[f"{key}__{m}__mean"] = _final_row_only(source[f"{key}__{m}__mean"])
            out[f"{key}__{m}__std"] = _final_row_only(source[f"{key}__{m}__std"])
            out[f"{key}__{m}__per_seed"] = _final_row_only(stack)
            summary[m][METRIC_KEYS[key]] = _across_seeds([float(np.nanmean(s[-1, :])) for s in stack])
        out[key] = means
    np.savez(paths.SPURIOUS_AGG / "results_test_agg.npz", **out)
    columns = ["BalAcc", "AccParity", "TopRate"] + [METRIC_KEYS[k] for k in keys if k in ("eo_true", "worst_group")]
    _write_summary_csv(paths.SPURIOUS_AGG / "results_test_summary.csv", methods, len(source["seeds"]), columns, summary)
    print("Wrote results_test_agg.npz and results_test_summary.csv from results_agg.npz")
    return 0


def main() -> int:
    requested = requested_seeds(sys.argv)
    if "--sync-test-view" in sys.argv:
        return sync_test_view()
    if "--tradeoff" in sys.argv:
        return aggregate_tradeoff(requested)
    stem = "results_ablations" if "--ablations" in sys.argv else "results"
    return aggregate(f"{stem}.npz", str(paths.SPURIOUS_AGG / f"{stem}_agg.npz"),
                     str(paths.SPURIOUS_AGG / f"{stem}_summary.csv"), requested)


if __name__ == "__main__":
    sys.exit(main())
