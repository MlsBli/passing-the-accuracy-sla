"""results/figures/spurious/motivation.pdf: (a) average balanced accuracy over seen tasks, (b) current-task AP gap.

    python evaluation/spurious/plot_motivation.py
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea import plot_style as S

S.set_style()
data    = S.load_agg(paths.SPURIOUS_AGG, "results")
states  = data["states"].tolist()
N       = len(states)
bal_acc = data["bal_acc"].item()
eo      = data["eo"].item()

TICKS   = [S.task_tick(s) for s in states]
x       = np.arange(N)
METHODS = S.METHODS["spurious"]


def _row_avg(mat, t):
    """Mean of the finite cells of `mat: [N, N]` row t over columns 0..t; NaN if none is finite."""
    vals = [mat[t, i] for i in range(t + 1) if np.isfinite(mat[t, i])]
    return float(np.mean(vals)) if vals else np.nan


acc_series = {m: [_row_avg(bal_acc[m], t) for t in range(N)] for m in METHODS}
# Panel (b): current task right after training, the diagonal.
eo_series  = {m: [eo[m][t, t] for t in range(N)] for m in METHODS}

# +/-1 SD across seeds of each per-seed curve; a per-cell SD would understate panel (a)'s averages.
_extractors = {
    "acc": lambda mat: np.array([_row_avg(mat, t) for t in range(N)]),
    "eo":  lambda mat: np.array([mat[t, t] for t in range(N)]),
}


def _band(key, method, which):
    """[N] per-task SD across seeds of the `which` series."""
    return np.nanstd(np.asarray(S.per_seed_stat(data, key, method, _extractors[which]), dtype=float), axis=0, ddof=1)


acc_sd = {m: _band("bal_acc", m, "acc") for m in METHODS}
eo_sd  = {m: _band("eo", m, "eo") for m in METHODS}


def _draw_panel(ax, series, sds, anchor_zero, ylabel, title):
    """Lines with +/-1 SD bands over the shaded shortcut tasks."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", **S.GRID_KW)

    for m in METHODS:
        style = S.line_style(m)
        ax.plot(x, series[m], label=S.display_name(m), **style)
        mu = np.asarray(series[m], dtype=float)
        ax.fill_between(x, mu - sds[m], mu + sds[m], color=style.get("color", "0.4"), alpha=S.BAND_ALPHA, lw=0, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(TICKS)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=6)
    ax.set_xlim(-0.4, N - 0.6)
    extents = [np.asarray(series[m], dtype=float) + sign * sds[m]
               for m in METHODS for sign in (-1, 1)]
    ax.set_ylim(*S.tight_ylim(list(series.values()) + extents,
                              anchor_zero=anchor_zero))
    ax.tick_params(axis="x", length=0)
    S.annotate_shortcut_band(ax, states)


fig, axes = plt.subplots(1, 2, figsize=(S.FIG_W, 2.5),
                         layout="constrained")

panels = [
    (axes[0], acc_series, acc_sd, False,
     r"Avg. seen-task accuracy $\uparrow$",
     "(a) Accuracy across methods"),
    (axes[1], eo_series, eo_sd, True,
     f"Current-task {S.D_AP} $\\downarrow$",
     "(b) Current-task fairness"),
]

for panel in panels:
    _draw_panel(*panel)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=3,
           frameon=True, edgecolor="0.80",
           title=f"shaded: {S.spread_note(data)}",
           title_fontsize=6.5)

S.save(fig, paths.SPURIOUS_FIGURES / "motivation.pdf")
