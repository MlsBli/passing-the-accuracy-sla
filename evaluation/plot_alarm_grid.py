#!/usr/bin/env python3
"""plot_alarm_grid.py — the monitor threshold grid as paper/figures/alarm_grid.pdf.

Reads results/controls/no_retraining/alarm_grid.csv (written by evaluation/no_retraining.py).
Each cell is one (accuracy tolerance, gap threshold) pair, coloured by the alarm
outcome that at least MAJORITY of the seeds share. A cell where no outcome reaches
that is left white. The cross marks the paper's headline thresholds.

    ~/CL-Fairness-CLEA/.venv/bin/python evaluation/plot_alarm_grid.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import NO_RETRAINING, PAPER_ONLY_FIGURES, ROOT

GRID = NO_RETRAINING / "alarm_grid.csv"
OUT = PAPER_ONLY_FIGURES / "alarm_grid.pdf"
sys.path.insert(0, str(ROOT / "evaluation" / "spurious"))

# (benchmark, gap metric, method, panel title). Spurious Shift uses the paper's
# accuracy-parity monitor; Bias in Bios uses equalized odds, its reported metric.
PANELS = [
    ("spurious", "ap", "der_pp", "Spurious Shift: DER++"),
    ("spurious", "ap", "joint_retrain", "Spurious Shift: joint retrain"),
    ("spurious", "ap", "fair_derpp", "Spurious Shift: Fair-DER++"),
    ("spurious", "ap", "fair_gem", "Spurious Shift: FAIR-GEM"),
    ("bios", "eo", "derpp", "Bias in Bios: DER++"),
    ("bios", "eo", "joint_retrain", "Bias in Bios: joint retrain"),
    ("bios", "eo", "fair_derpp", "Bias in Bios: Fair-DER++"),
    ("bios", "eo", "fsw", "Bias in Bios: FSW"),
]
OUTCOMES = ("utility_only", "disparity_only", "both", "neither")
LABELS = ("accuracy alarm only", "disparity alarm only", "both alarms", "neither")
# Outcome colours share no hue with the method palette (blue means "ours"); the
# failure the paper is about, disparity only, is the strongest.
COLORS = ("#E9C46A", "#B23A48", "#6D597A", "#EDEDED")
MAJORITY = 8   # of the 10 seeds
HEADLINE = (10, 0.15)  # tau in points, gamma: \MonAccTol, \MonGapTol


def outcome_grid(rows: list[dict], bench: str, metric: str, method: str):
    """Returns (acc_tols in points [A], gap_tols [G], grid [G, A]), where grid holds the
    index into OUTCOMES of the majority outcome, or -1 when none reaches MAJORITY."""
    sel = [r for r in rows if (r["benchmark"], r["gap_metric"], r["method"]) == (bench, metric, method)]
    assert sel, f"no grid rows for {bench}/{metric}/{method}"
    assert {r["n_seeds"] for r in sel} == {"10"}, f"{method}: expected 10 seeds"
    accs = sorted({float(r["acc_tol"]) for r in sel})
    gaps = sorted({float(r["gap_tol"]) for r in sel})
    grid = np.full((len(gaps), len(accs)), -1)
    for r in sel:
        counts = [int(r[o]) for o in OUTCOMES]
        best = int(np.argmax(counts))
        if counts[best] >= MAJORITY:
            grid[gaps.index(float(r["gap_tol"])), accs.index(float(r["acc_tol"]))] = best
    return 100 * np.array(accs), np.array(gaps), grid


def cell_edges(centres: np.ndarray) -> np.ndarray:
    """Cell boundaries for evenly spaced centres. centres: [n] -> [n + 1]."""
    step = centres[1] - centres[0]
    return np.append(centres - step / 2, centres[-1] + step / 2)


def draw(ax, accs, gaps, grid, title: str) -> None:
    """Paint one panel: grid [G, A] of outcome indices over the cell centres accs [A]
    and gaps [G], white where grid is -1, with the headline thresholds crossed."""
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(("white",) + COLORS)
    ax.pcolormesh(cell_edges(accs), cell_edges(gaps), grid + 1, cmap=cmap,
                  vmin=-0.5, vmax=len(COLORS) + 0.5, shading="flat")
    ax.plot(*HEADLINE, marker="+", color="black", markersize=7, markeredgewidth=1.2)
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=6)


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import plot_style as S

    S.set_style()
    with GRID.open() as fh:
        rows = list(csv.DictReader(fh))
    fig, axes = plt.subplots(2, 4, figsize=(S.FULL_W, 3.7), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, (bench, metric, method, title) in zip(axes.flat, PANELS):
        draw(ax, *outcome_grid(rows, bench, metric, method), title)
    fig.supxlabel(r"accuracy tolerance $\tau$ (points)", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"gap threshold $\gamma$", fontsize=7)
    handles = [Patch(facecolor=c, edgecolor="0.6", linewidth=0.6, label=l) for c, l in zip(COLORS, LABELS)]
    handles.append(Patch(facecolor="white", edgecolor="0.6", linewidth=0.6, label=f"no outcome on {MAJORITY}+ seeds"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=6.5,
               frameon=False)
    fig.savefig(OUT, metadata={"Creator": "evaluation/plot_alarm_grid.py", "CreationDate": None})
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
