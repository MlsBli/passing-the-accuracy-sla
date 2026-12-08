"""FAIR-GEM and Fair-DER++ ablation figures into results/figures/spurious/ablations/.

    python evaluation/spurious/plot_ablations.py
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea import plot_style as S

S.set_style()
test_data, ablation_data = S.load_agg(paths.SPURIOUS_AGG, "results_test"), S.load_agg(paths.SPURIOUS_AGG, "results_ablations")
abl_bal_acc = ablation_data["bal_acc"].item()
all_bal_acc = {**test_data["bal_acc"].item(), **abl_bal_acc}
all_eo = {**test_data["eo"].item(), **ablation_data["eo"].item()}


def _err(variant, key):
    """Sample SD across seeds of the per-seed final-row mean, from the aggregate that supplied the bar."""
    return S.seed_sd_of(ablation_data if variant in abl_bal_acc else test_data, key, variant, S.final_row_mean)


_SWEEP = ("alpha_low", "alpha_high", "beta_low", "beta_high")
FAIR_GEM_VARIANTS = ["fair_gem"] + [f"fair_gem_{v}" for v in
                                    ("static_eps", "avg_grad", "topk_dro", "uniform_memory", *_SWEEP)]
FAIR_DERPP_VARIANTS = ["fair_derpp"] + [f"fair_derpp_{v}" for v in ("static_eps", "avg_grad", "uniform_memory", *_SWEEP)]

_LABELS = {
    "fair_gem":              "FAIR-GEM",
    "fair_gem_static_eps":   "Static $\\varepsilon$",
    "fair_gem_avg_grad":     "Avg grad",
    "fair_gem_topk_dro":     "Top-$k$ DRO",
    "fair_gem_uniform_memory": "Uniform memory",
    "fair_gem_alpha_low":     "$0.75\\alpha$",
    "fair_gem_alpha_high":    "$1.25\\alpha$",
    "fair_gem_beta_low":      "$0.75\\beta$",
    "fair_gem_beta_high":     "$1.25\\beta$",
    "fair_derpp":            "Fair-DER++",
    "fair_derpp_static_eps": "Static $\\varepsilon$",
    "fair_derpp_avg_grad":   "Avg grad",
    "fair_derpp_uniform_memory": "Uniform memory",
    # Fair-DER++'s replay weights are also alpha/beta, so name the eps parameters or "0.75a" reads as replay.
    "fair_derpp_alpha_low":   "$0.75\\varepsilon_\\alpha$",
    "fair_derpp_alpha_high":  "$1.25\\varepsilon_\\alpha$",
    "fair_derpp_beta_low":    "$0.75\\varepsilon_\\beta$",
    "fair_derpp_beta_high":   "$1.25\\varepsilon_\\beta$",
}

_ABL_COLOR = "0.68"  # ablations are gray so the full method stands out


def _draw_ablation_panel(ax, variants, vals, errs, ylabel):
    """Full method first, edged, with a dashed line at its value."""
    x = np.arange(len(variants))
    ax.set_axisbelow(True)
    ax.grid(axis="y", **S.GRID_KW)

    bars = ax.bar(x, vals, color=[S.METHOD_COLORS[variants[0]]] + [_ABL_COLOR] * (len(variants) - 1),
                  width=S.BAR_WIDTH, zorder=2,
                  edgecolor=S.BAR_EDGE, linewidth=S.BAR_EDGE_W,
                  yerr=errs, error_kw=dict(zorder=5, **S.ERRORBAR_KW))

    S.mark_our_bars(bars, variants)

    ax.axhline(vals[0], color=S.METHOD_COLORS[variants[0]], lw=0.9, ls=(0, (4, 3)), zorder=1, alpha=0.75)
    ax.set_ylim(0, max(v + e for v, e in zip(vals, errs)) * 1.10)

    ax.set_xticks(x)
    ax.set_xticklabels([_LABELS[v] for v in variants],
                       rotation=90, ha="center", va="top")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.65, len(variants) - 0.35)


def _plot_ablation_group(variants, name):
    panel_specs = [
        ([S.final_row_mean(all_bal_acc[v]) for v in variants], [_err(v, "bal_acc") for v in variants],
         r"Balanced accuracy $\uparrow$"),
        ([S.final_row_mean(all_eo[v]) for v in variants], [_err(v, "eo") for v in variants],
         f"Accuracy-parity gap {S.D_AP} $\\downarrow$"),
    ]
    color = S.METHOD_COLORS[variants[0]]
    legend = [
        mpatches.Patch(facecolor=color, edgecolor=S.OURS_EDGE, label=f"{S.STAR} full method"),
        mpatches.Patch(facecolor=_ABL_COLOR, edgecolor=S.BAR_EDGE, label="ablation variant"),
        plt.Line2D([0], [0], color=color, lw=0.9, ls=(0, (4, 3)), alpha=0.75, label="full-method level"),
        plt.Line2D([0], [0], color=S.ERRORBAR_KW["ecolor"], lw=S.ERRORBAR_KW["elinewidth"], marker="|",
                   markersize=5, label=S.seed_note(ablation_data)),
    ]

    # height leaves room for the vertical tick labels
    fig, axes = plt.subplots(1, 2, figsize=(S.FIG_W, 2.9),
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, wspace=0.18)
    for ax, spec in zip(axes, panel_specs):
        _draw_ablation_panel(ax, variants, *spec)

    fig.legend(handles=legend,
               loc="outside upper center", ncol=2,
               frameon=True, edgecolor="0.80", fontsize=7.5,
               handlelength=2.2, columnspacing=2.5)
    S.save(fig, paths.SPURIOUS_FIGURES / "ablations" / name)


if __name__ == "__main__":
    _plot_ablation_group(FAIR_GEM_VARIANTS, "ablations_fair_gem.pdf")
    _plot_ablation_group(FAIR_DERPP_VARIANTS, "ablations_fair_derpp.pdf")
    print("Done. Figures written to results/figures/spurious/ablations/")
