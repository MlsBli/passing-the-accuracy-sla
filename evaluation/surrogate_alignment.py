"""Spearman rho, with a method-seed cluster-bootstrap CI, between each CE group-loss surrogate and fairness metric over
(method, seed, train task, eval task) cells; pooled and within method, since pooled rho can come from between-method spread.

    python evaluation/surrogate_alignment.py --code-dir clea/spurious|clea/bios
    python evaluation/surrogate_alignment.py --code-dir clea/bios --methods joint_retrain,derpp,fsw,fair_derpp,fairl --suffix _nondegenerate
"""

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.paths import BIOS, BIOS_AGG, BIOS_DIAG, BIOS_FIGURES, SPURIOUS, SPURIOUS_AGG, SPURIOUS_DIAG, SPURIOUS_FIGURES

# --code-dir's suite -> (run root holding runs/seed*/, aggregates, diagnostics, figures)
SUITES = {"spurious": (SPURIOUS, SPURIOUS_AGG, SPURIOUS_DIAG, SPURIOUS_FIGURES),
          "bios": (BIOS, BIOS_AGG, BIOS_DIAG, BIOS_FIGURES)}


SURROGATES = ["loss_gap", "loss_gap_cond"]
METRICS = ["eo", "eo_true", "tpr", "acc_parity", "dp"]  # whichever exist
LABELS = {"eo_true": "EO gap", "tpr": "TPR gap", "acc_parity": "AP gap", "dp": "DP gap",
          "loss_gap": "Loss gap", "loss_gap_cond": "Label-conditioned\nloss gap"}
N_BOOT = 1000


def _seed_tables(code_dir, agg_dir):
    """(keys, [(seed label, methods, {key: {method: [T, T]}})]) from runs/seed*/results.npz, else from
    results_agg.npz's per-seed matrices; keys are the SURROGATES and METRICS present, in that order."""
    files = sorted(glob.glob(os.path.join(code_dir, "runs", "seed*", "results.npz")))
    if files:
        runs = [np.load(f, allow_pickle=True) for f in files]
        keys = [k for k in SURROGATES + METRICS if k in runs[0].files]
        return keys, [(os.path.basename(os.path.dirname(f)), [str(m) for m in d["methods"]],
                       {k: d[k].item() for k in keys}) for f, d in zip(files, runs)]
    data = np.load(os.path.join(agg_dir, "results_agg.npz"), allow_pickle=True)
    methods = [str(m) for m in data["methods"]]
    keys = [k for k in SURROGATES + METRICS if any(f"{k}__{m}__per_seed" in data.files for m in methods)]
    per_seed = {(k, m): data[f"{k}__{m}__per_seed"] for k in keys for m in methods}  # NpzFile rereads on access
    return keys, [(f"seed{int(s)}", methods, {k: {m: per_seed[k, m][i] for m in methods} for k in keys})
                  for i, s in enumerate(data["seeds"])]


def _append_finite(cols, labels, clusters, mats, method, seed_label):
    """Append the cells finite in every matrix of mats to cols, with each cell's method and method:seed cluster."""
    idx = np.where(np.logical_and.reduce([np.isfinite(v) for v in mats.values()]))
    for k, v in mats.items():
        cols[k].extend(v[idx].tolist())
    labels += [method] * len(idx[0])
    clusters += [f"{method}:{seed_label}"] * len(idx[0])


def _load_cells(code_dir, agg_dir):
    """(cols, labels, clusters, surro, mets): cols[key] the cells finite in every key [N]; labels, clusters [N]."""
    keys, tables = _seed_tables(code_dir, agg_dir)
    cols, labels, clusters = {k: [] for k in keys}, [], []
    for seed_label, methods, by_key in tables:
        for m in methods:
            _append_finite(cols, labels, clusters, {k: np.asarray(by_key[k][m], dtype=float) for k in keys},
                           m, seed_label)
    return ({k: np.asarray(v) for k, v in cols.items()}, np.asarray(labels), np.asarray(clusters),
            [k for k in keys if k in SURROGATES], [k for k in keys if k in METRICS])


def _rho_ci(x, y, clusters, rng):
    """(rho, lo, hi): Spearman rho of y on x [N] with a 95% percentile CI over N_BOOT method-seed cluster resamples."""
    rho = spearmanr(x, y).statistic
    unique = np.unique(clusters)
    boots = []
    for _ in range(N_BOOT):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.flatnonzero(clusters == cluster)
                              for cluster in sampled])
        boots.append(spearmanr(x[idx], y[idx]).statistic)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return rho, lo, hi


def _within_method_rhos(x, y, labels, methods):
    """Spearman rho within each method with at least 8 cells. x, y, labels: [N]."""
    sels = [labels == meth for meth in methods]
    return [spearmanr(x[sel], y[sel]).statistic for sel in sels if sel.sum() >= 8]


def _alignment_rows(cols, labels, clusters, methods, surro, mets):
    """Two rows per (surrogate, metric): pooled rho with its cluster-bootstrap CI; mean and range of within-method rhos."""
    rng = np.random.default_rng(0)
    rows = []
    for s in surro:
        for m in mets:
            rho, lo, hi = _rho_ci(cols[s], cols[m], clusters, rng)
            rows.append({"surrogate": s, "metric": m, "scope": "pooled",
                         "n": len(labels), "rho": rho, "ci_lo": lo, "ci_hi": hi})
            within = _within_method_rhos(cols[s], cols[m], labels, methods)
            rows.append({"surrogate": s, "metric": m, "scope": "within-method-mean",
                         "n": len(labels),
                         "rho": float(np.nanmean(within)) if within else float("nan"),
                         "ci_lo": float(np.nanmin(within)) if within else float("nan"),
                         "ci_hi": float(np.nanmax(within)) if within else float("nan")})
    return rows


def _write_csv(rows, out_csv):
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}")
    for r in rows:
        print(f"  {r['surrogate']:>14} vs {r['metric']:<11} [{r['scope']:>18}] "
              f"rho={r['rho']:+.3f}  ({r['ci_lo']:+.3f},{r['ci_hi']:+.3f})  n={r['n']}")


def _scatter_by_method(ax, x, y, labels, methods, style, legend):
    """x, y, labels: [N]; legend=True names the methods."""
    for meth in methods:
        sel = labels == meth
        ax.scatter(x[sel], y[sel], s=6, alpha=0.55, color=style.METHOD_COLORS[meth],
                   label=style.display_name(meth, mark=False) if legend else None)


def _plot_grid(cols, labels, methods, surro, mets, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from clea import plot_style
    plot_style.set_style()
    fig, axes = plt.subplots(len(surro), len(mets), figsize=(plot_style.FIG_W, 3.35), squeeze=False)
    for i, s in enumerate(surro):
        for j, m in enumerate(mets):
            ax = axes[i][j]
            _scatter_by_method(ax, cols[s], cols[m], labels, methods, plot_style, legend=i == j == 0)
            ax.set_xlabel(LABELS[s])
            ax.set_ylabel(("AP gap" if "eo_true" in mets else "EO gap") if m == "eo" else LABELS[m])
    handles, legend_labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=5,
               frameon=False, markerscale=1.8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.8, h_pad=0.8)
    plot_style.save(fig, out_pdf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True, help="the suite package: clea/spurious or clea/bios")
    ap.add_argument("--methods", default=None,
                    help="comma-list; restrict to these methods (e.g. exclude "
                         "collapsed models whose degenerate EO dilutes the pool)")
    ap.add_argument("--suffix", default="", help="output filename suffix")
    args = ap.parse_args()

    code_dir, agg_dir, diag_dir, fig_dir = SUITES[Path(args.code_dir).name]
    cols, labels, clusters, surro, mets = _load_cells(code_dir, agg_dir)
    if args.methods:
        wanted = args.methods.split(",")
        unknown = set(wanted) - set(labels.tolist())
        if unknown:
            raise SystemExit(f"--methods names methods with no cells: {sorted(unknown)}")
        keep = np.isin(labels, wanted)
        cols = {k: v[keep] for k, v in cols.items()}
        labels = labels[keep]
        clusters = clusters[keep]
    methods = sorted(set(labels.tolist()))
    rows = _alignment_rows(cols, labels, clusters, methods, surro, mets)
    _write_csv(rows, os.path.join(diag_dir, f"surrogate_alignment{args.suffix}.csv"))
    _plot_grid(cols, labels, methods, surro, mets, os.path.join(fig_dir, f"surrogate_alignment{args.suffix}.pdf"))


if __name__ == "__main__":
    main()
