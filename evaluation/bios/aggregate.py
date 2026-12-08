"""Per-seed Bias in Bios runs (runs/seed*/<stem>.npz) into <stem>_agg.npz and <stem>_summary.csv; BWT per seed, then averaged.
`eo` is the equalized-odds gap and `acc_parity` the accuracy-parity gap.

    python evaluation/bios/aggregate.py [--all] [--seeds 0 1 2]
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

# Reporting order: the deployed head is primary, the probes are diagnostics.
PROTOCOLS = ["results.npz", "results_test.npz", "results_retune.npz", "results_retune_fair.npz",
             "results_probe_shared.npz", "results_probe_shared_fair.npz", "results_knn_shared.npz",
             "results_ncm_full.npz"]
METRIC_KEYS = {"acc": "Acc", "bal_acc": "BalAcc", "worst_group": "WorstGroup", "eo": "EO",
               "acc_parity": "AccParity", "dp": "DP", "tpr": "TPRGap", "loss_gap": "LossGap",
               "loss_gap_cond": "LossGapCond"}
REFERENCES = {"fair_gem": "agem", "fair_derpp": "derpp"}


def _quiet(fn, *args, **kwargs):
    """fn(...) with numpy's all-NaN-slice warnings silenced; upper-triangle cells are NaN by design."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(*args, **kwargs)


def _final_row_mean(matrix: np.ndarray) -> float:
    """Mean over the tasks evaluated after the last task: the headline number."""
    T = matrix.shape[0]
    return float(_quiet(np.nanmean, matrix[T - 1, :T]))


def _write_runtime_summary(loaded, methods, seeds) -> None:
    """runtime_summary.csv: mean and sample sd over seeds of total seconds and of the overhead ratio."""
    totals = {m: np.array([np.nansum(data["runtime"].item()[m]) for data in loaded]) for m in methods}
    with open(paths.BIOS_AGG / "runtime_summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["method", "n_seeds", "seeds", "total_seconds_mean", "total_seconds_std",
                                                "reference", "overhead_ratio_mean", "overhead_ratio_std"])
        writer.writeheader()
        for m in methods:
            ref = REFERENCES.get(m, "")
            ratios = totals[m] / totals[ref] if ref else None
            writer.writerow({"method": m, "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds)),
                             "total_seconds_mean": f"{np.mean(totals[m]):.3f}",
                             "total_seconds_std": f"{sample_std(totals[m]):.3f}", "reference": ref,
                             "overhead_ratio_mean": "" if ratios is None else f"{np.mean(ratios):.4f}",
                             "overhead_ratio_std": "" if ratios is None else f"{sample_std(ratios):.4f}"})
    print("Wrote runtime_summary.csv")


def aggregate(filename: str, requested: list[int] | None) -> int:
    """<stem>_agg.npz ('<key>__<m>__mean'/'__std' [T, T] with population std, '__per_seed' [S, T, T]) and
    the summary CSV; a protocol absent from every seed is skipped (the frozen clone lacks some readouts)."""
    stem = filename.removesuffix(".npz")
    out_npz, out_csv = os.path.join(paths.BIOS_AGG, f"{stem}_agg.npz"), os.path.join(paths.BIOS_AGG, f"{stem}_summary.csv")
    seed_dirs = aggregation.seed_dirs(paths.BIOS_RUNS, requested)
    if absent := [d for d in seed_dirs if not os.path.isdir(d)]:
        raise SystemExit(f"requested seed directories absent: {', '.join(absent)}")
    present = [d for d in seed_dirs if os.path.exists(os.path.join(d, filename))]
    if not present:
        print(f"  {filename}: not found in any seed directory — skipping")
        return 0
    loaded = [np.load(os.path.join(d, filename), allow_pickle=True) for d in present]
    methods, states = [str(m) for m in loaded[0]["methods"]], [str(s) for s in loaded[0]["states"]]
    seeds = [int(os.path.basename(d).removeprefix("seed")) for d in present]
    print(f"\n{filename}: {len(loaded)} seeds {seeds}")

    agg, mean_metrics, summary, columns = {}, {}, {m: {} for m in methods}, []
    for key in (k for k in METRIC_KEYS if k in loaded[0].files):  # the probe readouts record no loss gaps
        columns.append(METRIC_KEYS[key])
        mean_metrics[key] = {}
        for m in methods:
            stack = np.stack([data[key].item()[m] for data in loaded])  # [S, T, T]
            agg[f"{key}__{m}__mean"], agg[f"{key}__{m}__std"] = _quiet(np.nanmean, stack, axis=0), _quiet(np.nanstd, stack, axis=0)
            mean_metrics[key][m] = agg[f"{key}__{m}__mean"]
            agg[f"{key}__{m}__per_seed"] = stack  # for the paired permutation tests
            per_seed = [_final_row_mean(s) for s in stack]
            summary[m][METRIC_KEYS[key]] = (float(np.mean(per_seed)), sample_std(per_seed))
    bwt = {m: [backward_transfer(d["bal_acc"].item()[m]) for d in loaded] for m in methods}
    if not np.all(np.isnan(bwt[methods[0]])):  # readouts without a diagonal have no transfer metrics
        columns += ["Acc-BWT", "F-BWT"]
        for m in methods:
            fbwt = [backward_transfer(d["eo"].item()[m], fairness=True) for d in loaded]
            summary[m]["Acc-BWT"] = (float(np.nanmean(bwt[m])), float(np.nanstd(bwt[m])))
            summary[m]["F-BWT"] = (float(np.nanmean(fbwt)), float(np.nanstd(fbwt)))

    np.savez(out_npz, seeds=np.array(seeds), methods=methods, states=states, **mean_metrics, **agg)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "n_seeds"] + [c for col in columns for c in (f"{col}_mean", f"{col}_std")])
        writer.writerows([m, len(loaded)] + [f"{v:.4f}" for col in columns for v in summary[m][col]] for m in methods)
    if filename == "results.npz":
        _write_runtime_summary(loaded, methods, seeds)
    print(f"{'Method':<16}" + "".join(f"{c:>18}" for c in columns))
    for m in methods:
        print(f"{m:<16}" + "".join(f"{summary[m][c][0]:>11.3f} ±{summary[m][c][1]:<5.3f}" for c in columns))
    print(f"Wrote {out_npz} and {out_csv}")
    return 0


def main() -> int:
    requested = requested_seeds(sys.argv)
    return max(aggregate(f, requested) for f in (PROTOCOLS if "--all" in sys.argv else ["results.npz"]))


if __name__ == "__main__":
    sys.exit(main())
