"""plot_venue_figures.py — the three venue figures drawn into paper/figures/.

All three are drawn from tracked artifacts; none needs a training run.

  collapse_artifact.pdf   Deployed-head equalized odds against balanced accuracy
                          on Bias in Bios. Makes the evaluation trap visible in
                          one frame: the lowest gaps belong to the models that
                          stopped working.

  monitor_simulation.pdf  A retention monitor and a disparity monitor over the
                          Spurious Shift task sequence, with the alarm bands
                          drawn. Shows the regime in which the utility monitor
                          stays silent while disparity climbs.

  budget_recovery.pdf     Balanced accuracy and the AP gap on Bias in Bios after a
                          test-time repair with B labelled examples.

Regenerate with the pinned Matplotlib (requirements.txt: matplotlib~=3.11.1).
The output is deterministic under that pin -- regenerating reproduces the tracked
PDFs pixel for pixel -- but not across minor versions: 3.10.6 renders the same
data with a different dash phase and different alpha compositing where the
threshold line crosses a fill_between band, which made the alarm threshold in
the monitor figure noticeably fainter. The monitor and collapse figures carry an
alarm or collapse threshold that is the point of the plot, so use the pin.

Usage:
    python evaluation/plot_venue_figures.py
"""

from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import BIOS_AGG, PAPER_ONLY_FIGURES, ROOT, SPURIOUS_AGG

OUT = PAPER_ONLY_FIGURES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from clea import plot_style as ps  # noqa: E402

# Thresholds must match evaluation/venue_studies.py, which produces the numbers the
# manuscripts quote alongside these figures.
ACC_TOL = 0.10
GAP_TOL = 0.15
COLLAPSE_FLOOR = 0.5  # the utility floor Table 2 uses to gate deployed-head EO

# This figure is placed at 0.86\linewidth (the manuscripts keep it narrower
# than the body width). plot_style sizes text on the assumption that a figure
# is generated at the width it is placed at, so generating at full COL_W made
# every point size render at 86% of its nominal value -- the method labels
# landed at 4.8pt. Generating at the placement width restores the 1:1
# mapping, and the labels then sit at the 6.5pt floor the other figures use.
PLACED_FRAC = 0.86
PLACED_W = PLACED_FRAC * 5.5


# Hand-placed label offsets (dx, dy, ha) for the collapse figure: the collapsed
# cluster and the functioning cluster are each tight enough that automatic
# placement overlaps.
LABEL_OFFSETS = {
    "finetune":      (0.018, 0.011, "left"),
    "group_dro":     (-0.018, 0.011, "right"),
    "agem":          (0.020, -0.004, "left"),
    "fair_gem":      (-0.020, -0.016, "right"),
    "fairl":         (0.020, 0.000, "left"),
    "derpp":         (0.000, -0.016, "center"),
    "fsw":           (-0.020, 0.004, "right"),
    "fair_derpp":    (0.018, 0.006, "left"),
    "joint_retrain": (0.018, 0.000, "left"),
}


def _save(fig, name: str) -> Path:
    """Writes fig to paper/figures/<name> and closes it; returns the path."""
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _line_style(method: str) -> dict:
    """Line keyword arguments for one method in the monitor and budget figures."""
    return dict(color=ps.METHOD_COLORS.get(method, "0.4"),
                marker=ps.MARKERS.get(method, "o"), ms=3.0,
                lw=1.6 if method in ps.OURS else 1.1,
                label=ps.display_name(method))


def _plot_band(ax, x, mu, sd, method: str) -> None:
    """The line mu with a ±sd band, in the method's style. x, mu, sd: [n]."""
    ax.plot(x, mu, **_line_style(method))
    ax.fill_between(x, mu - sd, mu + sd, alpha=0.13,
                    color=ps.METHOD_COLORS.get(method, "0.4"), lw=0)


def _collapse_point(ax, method: str, row: dict, label: bool = True) -> None:
    """One method's mean, its ±SD bars on both axes and, unless `label` is False,
    its label, from a results_test_summary.csv row."""
    acc = float(row["BalAcc_mean"])
    eo = float(row["EO_mean"])
    ax.errorbar(acc, eo, xerr=float(row["BalAcc_std"]), yerr=float(row["EO_std"]), fmt="none",
                ecolor=ps.METHOD_COLORS.get(method, "0.4"),
                elinewidth=0.7, alpha=0.65, zorder=2)
    ax.scatter(acc, eo, s=46 if method in ps.OURS else 34,
               color=ps.METHOD_COLORS.get(method, "0.4"),
               marker=ps.MARKERS.get(method, "o"),
               edgecolor=ps.OURS_EDGE if method in ps.OURS else "0.25",
               linewidth=1.0 if method in ps.OURS else 0.5, zorder=3)
    if not label:
        return
    dx, dy, ha = LABEL_OFFSETS.get(method, (0.016, 0.004, "left"))
    ax.annotate(ps.display_name(method), (acc + dx, eo + dy),
                fontsize=6.5, color="0.25", ha=ha, va="center", zorder=4)


def collapse_artifact() -> Path:
    """Draws bios_collapse_artifact.pdf, deployed-head EO against balanced
    accuracy per method with the collapse floor shaded; returns its path."""
    with (BIOS_AGG / "results_test_summary.csv").open() as fh:
        rows = {r["method"]: r for r in csv.DictReader(fh)}

    fig, ax = plt.subplots(figsize=(PLACED_W, 2.9))
    ax.axvspan(0, COLLAPSE_FLOOR, color="#F2F2F2", lw=0, zorder=0)
    ax.axvline(COLLAPSE_FLOOR, color="#7F7F7F", lw=0.8, ls=(0, (4, 2)), zorder=1)
    # The collapsed heads sit on top of each other, so they share one label.
    cluster = [m for m, r in rows.items() if float(r["BalAcc_mean"]) < 0.3]
    for method, row in rows.items():
        _collapse_point(ax, method, row, label=method not in cluster)
    if cluster:  # beside the cluster, just right of its widest error bar
        at = (max(float(rows[m]["BalAcc_mean"]) + float(rows[m]["BalAcc_std"]) for m in cluster) + 0.012,
              np.mean([float(rows[m]["EO_mean"]) for m in cluster]) + 0.012)
        ax.annotate("\n".join(ps.display_name(m) for m in cluster), at,
                    fontsize=6.5, color="0.25", ha="left", va="center", zorder=4)

    ax.set_xlabel("Deployed-head balanced accuracy $\\uparrow$")
    ax.set_ylabel(ps.D_EO + " $\\downarrow$")
    ax.set_xlim(0.10, 0.96)
    ax.set_ylim(-0.015, 0.215)
    ax.annotate("collapsed: gaps are artifacts",
                (0.125, 0.196), fontsize=6.5, color="0.35", va="top")
    ax.annotate("functioning models", (0.94, 0.196), fontsize=6.5,
                color="0.35", va="top", ha="right")
    fig.tight_layout(pad=0.3)
    return _save(fig, "bios_collapse_artifact.pdf")


def _past_task_curves(acc: np.ndarray, gap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (drops, gaps), each [S, T]: after task t, the mean over past tasks
    i < t of the accuracy change acc[s, t, i] - acc[s, i, i] and of the gap
    gap[s, t, i]; NaN at t = 0. acc, gap: [S, T, T], indexed [seed, after, on]."""
    n_seeds, T, _ = acc.shape
    drops, gaps = [], []
    for s in range(n_seeds):
        drops.append([np.nan if t == 0 else
                      float(np.nanmean([acc[s, t, i] - acc[s, i, i]
                                        for i in range(t)]))
                      for t in range(T)])
        gaps.append([np.nan if t == 0 else
                     float(np.nanmean([gap[s, t, i] for i in range(t)]))
                     for t in range(T)])
    return np.asarray(drops), np.asarray(gaps)


def monitor_simulation() -> Path:
    """Draws spurious_monitor_simulation.pdf, the past-task retention loss and AP
    gap after each task (seed mean ± SD) against the alarm thresholds; returns
    its path."""
    agg = np.load(SPURIOUS_AGG / "results_agg.npz", allow_pickle=True)
    shown = ["der_pp", "fair_derpp", "fsw", "agem"]

    fig, (ax_acc, ax_gap) = plt.subplots(1, 2, figsize=(ps.FIG_W, 2.35))

    for method in shown:
        drops, gaps = _past_task_curves(np.asarray(agg[f"bal_acc__{method}__per_seed"], dtype=float),
                                        np.asarray(agg[f"eo__{method}__per_seed"], dtype=float))
        x = np.arange(drops.shape[1])
        for ax, data, sign in ((ax_acc, drops, -1.0), (ax_gap, gaps, 1.0)):
            mu = np.nanmean(data, axis=0)
            sd = np.nanstd(data, axis=0, ddof=1)
            _plot_band(ax, x, sign * mu, sd, method)

    for ax, tol, title, ylab in (
            (ax_acc, ACC_TOL, "(a) What the accuracy monitor sees",
             "retention loss on past tasks $\\downarrow$"),
            (ax_gap, GAP_TOL, "(b) What the disparity monitor sees",
             ps.D_AP + " on past tasks $\\downarrow$")):
        ax.axhline(tol, color="#7F7F7F", lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.annotate(f"alarm threshold ({tol:.2f})", (1.06, tol + 0.015),
                    fontsize=6.5, color="0.35", ha="left")
        ax.set_xlabel("after training task")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_xlim(0.9, 5.1)
        ax.grid(axis="y", **ps.GRID_KW)
        ax.set_axisbelow(True)
    ax_acc.set_ylim(-0.025, 0.46)
    ax_gap.set_ylim(-0.025, 0.46)
    # The legend sits in (b), whose upper left the lines never reach.
    ax_gap.legend(*ax_acc.get_legend_handles_labels(), loc="upper left", ncol=2,
                  handlelength=1.6, columnspacing=1.0)
    # A-GEM leaves the top of (a); say so rather than letting the line vanish.
    ax_acc.annotate("A-GEM continues\noff-scale", (1.05, 0.44), fontsize=6.5,
                    color=ps.METHOD_COLORS["agem"], ha="left", va="top")
    fig.tight_layout(pad=0.35)
    return _save(fig, "spurious_monitor_simulation.pdf")


def _budget_rows() -> dict[str, list[dict]]:
    """ttbudget_summary.csv rows per method, in increasing budget."""
    rows = {}
    with (BIOS_AGG / "ttbudget_summary.csv").open() as fh:
        for r in csv.DictReader(fh):
            rows.setdefault(r["method"], []).append(r)
    for v in rows.values():
        v.sort(key=lambda r: float(r["budget"]))
    return rows


def budget_recovery() -> Path:
    """Draws bios_budget_recovery.pdf, what a labelled test-time repair buys;
    returns its path.

    Two panels because the finding has two halves that point in opposite
    directions: repair lifts a collapsed model at every budget, and leaves a
    working one below its own deployed head until the budget is large; and
    repair restores the disparity that collapse concealed.
    """
    rows = _budget_rows()
    shown = ["agem", "derpp", "fair_derpp", "finetune"]
    fig, (ax_a, ax_g) = plt.subplots(1, 2, figsize=(ps.FIG_W, 2.35))

    for method in shown:
        rs = rows[method]
        x = [max(float(r["budget"]), 12) for r in rs]   # 0 placed at the left edge
        for ax, col in ((ax_a, "bal_acc"), (ax_g, "acc_parity")):
            _plot_band(ax, x, np.asarray([float(r[f"{col}_mean"]) for r in rs]),
                       np.asarray([float(r[f"{col}_std"]) for r in rs]), method)
        # Deployed head as the line a repair has to beat, not just a point at B=0.
        ax_a.axhline(float(rs[0]["bal_acc_mean"]), lw=0.6, ls=(0, (1, 3)),
                     color=ps.METHOD_COLORS.get(method, "0.4"), alpha=0.7)

    for ax, ylab, title in (
            (ax_a, "balanced accuracy $\\uparrow$",
             "(a) What the repair recovers"),
            (ax_g, ps.D_AP + " $\\downarrow$",
             "(b) What the repair puts back")):
        ax.set_xscale("log")
        ax.set_xlabel("labelled examples per method ($B$; $0$ at left edge)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, alpha=0.18, lw=0.5)
        ax.set_axisbelow(True)
    ax_a.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=1,
                handlelength=1.6, borderaxespad=0.4)
    fig.tight_layout(pad=0.35)
    return _save(fig, "bios_budget_recovery.pdf")


if __name__ == "__main__":
    ps.set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (collapse_artifact, monitor_simulation, budget_recovery):
        p = fn()
        print(f"wrote {p.relative_to(ROOT)}")
