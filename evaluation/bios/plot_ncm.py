"""Bias in Bios deployed linear head vs nearest-class-mean balanced accuracy; a large NCM gain means only the head forgot.

    python evaluation/bios/plot_ncm.py
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea import plot_style as S

S.set_style()
METHODS = S.METHODS["bios"]


def plot_ncm_comparison():
    """ncm_comparison.pdf: per method, deployed-head vs NCM balanced accuracy averaged over the tasks after the last."""
    bal_acc = S.load_agg(paths.BIOS_AGG, "results_test")["bal_acc"].item()  # {m: [N, N]}
    ncm = S.load_agg(paths.BIOS_AGG, "results_ncm_full")["bal_acc"].item()
    x, labels = np.arange(len(METHODS)), [S.display_name(m) for m in METHODS]
    lin_vals = [S.final_row_mean(bal_acc[m]) for m in METHODS]
    ncm_vals = [S.final_row_mean(ncm[m]) for m in METHODS]

    # both bars take the method's color; the linear head is the lighter
    fig, ax = plt.subplots(figsize=(S.FIG_W, 3.3), layout="constrained")
    w = S.BAR_PAIR_WIDTH
    bars_lin = ax.bar(x - w / 2, lin_vals, width=w, color=S.method_colors(METHODS), alpha=0.45, edgecolor="0.5",
                      linewidth=S.BAR_PAIR_EDGE_W)
    bars_ncm = ax.bar(x + w / 2, ncm_vals, width=w, color=S.method_colors(METHODS), alpha=1.0, edgecolor=S.BAR_EDGE,
                      linewidth=S.BAR_PAIR_EDGE_W)
    S.mark_our_bars(bars_lin, METHODS)
    S.mark_our_bars(bars_ncm, METHODS)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel(r"Balanced accuracy $\uparrow$")
    ax.grid(axis="y", **S.GRID_KW)
    ax.set_axisbelow(True)

    fig.legend(handles=[
        mp.Patch(facecolor="0.7", alpha=0.5,  edgecolor="0.5", label="Linear head"),
        mp.Patch(facecolor="0.4", alpha=1.0,  edgecolor="0.35", label="NCM (encoder only)"),
        mp.Patch(facecolor="white", edgecolor=S.OURS_EDGE, linewidth=0.9,
                 label=f"{S.STAR} our methods (dark outline)"),
    ], loc="outside upper center", ncol=3)

    S.save(fig, paths.BIOS_FIGURES / "ncm_comparison.pdf")


if __name__ == "__main__":
    plot_ncm_comparison()
