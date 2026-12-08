"""Spurious Shift figures into results/figures/spurious/ from the cross-seed aggregates."""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea.aggregation import backward_transfer
from clea import plot_style as S

S.set_style()
data, data_test = S.load_agg(paths.SPURIOUS_AGG, "results"), S.load_agg(paths.SPURIOUS_AGG, "results_test")
states = data["states"].tolist()
N = len(states)
bal_acc, eo = data["bal_acc"].item(), data["eo"].item()
bal_acc_test, eo_test, dp_test = (data_test[k].item() for k in ("bal_acc", "eo", "dp"))
TICKS = [S.task_tick(s) for s in states]
METHODS = S.METHODS["spurious"]
UP, DN = r"$\uparrow$", r"$\downarrow$"


def _f_bwt(mat):
    return backward_transfer(mat, fairness=True)


def _errs(source, key, methods, fn):
    """Per-method ±1 SD across seeds of `fn` computed within each seed."""
    return [S.seed_sd_of(source, key, m, fn) for m in methods]


def _save(fig, name):
    S.save(fig, paths.SPURIOUS_FIGURES / name)


# ---- Summary bar charts ----

def _draw_summary_panel(ax, methods, vals, errs, ylabel, zero_line, zero_bottom=False):
    """Ours edged, dashed line at the oracle; dagger and star tags just past each whisker."""
    x = np.arange(len(methods))
    ax.set_axisbelow(True)
    ax.grid(axis="y", **S.GRID_KW)
    bars = ax.bar(x, vals, color=S.method_colors(methods), width=S.BAR_WIDTH, zorder=2,
                  edgecolor=S.BAR_EDGE, linewidth=S.BAR_EDGE_W,
                  yerr=errs, error_kw=dict(zorder=5, **S.ERRORBAR_KW))
    S.mark_our_bars(bars, methods)
    ax.set_ylim(*S.tight_ylim(vals, anchor_zero=zero_line, err=errs))
    if zero_bottom:
        ax.set_ylim(bottom=0)
    if zero_line:
        ax.axhline(0, color="0.45", lw=0.8, zorder=1)
    ax.axhline(vals[methods.index(S.ORACLE)], color="0.45", lw=0.9, ls=(0, (4, 3)), zorder=1, alpha=0.8)
    ylo, yhi = ax.get_ylim()
    for i, m in enumerate(methods):
        tag = S.DAGGER if m == S.ORACLE else S.STAR if m in S.OURS else None
        if tag:
            v, e = vals[i], errs[i]
            ax.text(i, (v + e + 0.025 * (yhi - ylo)) if v >= 0 else (v - e - 0.06 * (yhi - ylo)), tag,
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color="0.15", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([S.display_name(m) for m in methods], rotation=90, ha="center")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.65, len(methods) - 0.35)
    ax.tick_params(axis="x", length=0)


def _summary_figure(specs, legend, nrows, height, layout_kw, fontsize, columnspacing, name):
    fig, axes = plt.subplots(nrows, len(specs) // nrows, figsize=(S.FIG_W, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, **layout_kw)
    for idx, (ax, spec) in enumerate(zip(np.ravel(axes), specs)):
        _draw_summary_panel(ax, METHODS, *spec)
        if nrows == 2 and idx < 2:
            ax.tick_params(axis="x", labelbottom=False)
    fig.legend(handles=legend, loc="outside upper center", ncol=2, frameon=True, edgecolor="0.80",
               fontsize=fontsize, handlelength=2.2, columnspacing=columnspacing)
    _save(fig, name)


def plot_summary():
    """summary_{accuracy,fairness,main}.pdf: final balanced accuracy, accuracy BWT, final AP gap, fairness BWT."""
    # BWT needs the diagonal, so it reads the train-time file
    acc_specs = [
        ([S.final_row_mean(bal_acc_test[m]) for m in METHODS], _errs(data_test, "bal_acc", METHODS, S.final_row_mean),
         f"Balanced accuracy {UP}", False),
        ([backward_transfer(bal_acc[m]) for m in METHODS], _errs(data, "bal_acc", METHODS, backward_transfer),
         f"Accuracy BWT {UP}", True),
    ]
    fair_specs = [
        ([S.final_row_mean(eo_test[m]) for m in METHODS], _errs(data_test, "eo", METHODS, S.final_row_mean),
         f"Accuracy-parity gap {S.D_AP} {DN}", False, True),
        ([_f_bwt(eo[m]) for m in METHODS], _errs(data, "eo", METHODS, _f_bwt), f"Fairness BWT {UP}", True, False),
    ]
    legend = [
        mpatches.Patch(facecolor="white", edgecolor=S.OURS_EDGE, linewidth=0.9, label=f"{S.STAR} our methods (dark outline)"),
        Line2D([0], [0], color="0.45", lw=1.1, ls=(0, (4, 3)), label=f"{S.DAGGER} joint-training level"),
        # name the interval, so a whisker is never read as an SEM or CI
        Line2D([0], [0], color=S.ERRORBAR_KW["ecolor"], lw=S.ERRORBAR_KW["elinewidth"], marker="|",
               markersize=5, label=S.seed_note(data_test)),
    ]
    row_kw = dict(wspace=0.14)
    _summary_figure(acc_specs, legend, 1, 2.48, row_kw, 9, 2.5, "summary_accuracy.pdf")
    _summary_figure(fair_specs, legend, 1, 2.48, row_kw, 9, 2.5, "summary_fairness.pdf")
    _summary_figure(acc_specs + fair_specs, legend, 2, 4.05, dict(h_pad=0.06, wspace=0.14, hspace=0.08),
                    8.5, 2.2, "summary_main.pdf")


# ---- Forgetting heat-maps ----

_SEEN_CELLS = [(t, e) for t in range(N) for e in range(t + 1)]  # the lower triangle of an [N, N] matrix


def _draw_heatmap(ax, m, norm):
    """Per-cell SDs are unreadable at this size, so the title carries the SD of the seed-level final averages."""
    title = (f"{S.display_name(m)} (avg {S.final_row_mean(bal_acc[m]):.2f}$\\pm$"
             f"{S.seed_sd_of(data, 'bal_acc', m, S.final_row_mean):.3f})")
    return S.draw_heatmap(ax, bal_acc[m], norm, TICKS, title, lambda v: f"{v:.2f}".lstrip("0"), 6.5)


def plot_heatmaps():
    fig, axes = plt.subplots(3, 3, figsize=(S.FIG_W, S.FIG_W / 3 * 3 + 0.4 * 3), constrained_layout=True)
    norm = S.heatmap_norm(np.concatenate([[bal_acc[m][t, e] for t, e in _SEEN_CELLS] for m in METHODS]))
    for ax, m in zip(axes.flat, METHODS):
        im = _draw_heatmap(ax, m, norm)
    cbar = fig.colorbar(im, ax=axes.flatten().tolist(), fraction=0.020, pad=0.02)
    cbar.set_label("Balanced accuracy (greener = more accurate)", fontsize=8.0)
    cbar.outline.set_visible(False)
    _save(fig, "forgetting_heatmaps.pdf")


# ---- Trajectories ----

def _draw_trajectory_panel(ax, metric, key, ylabel, title, anchor_zero, extractor):
    """One panel of per-task curves with a ±1 SD band across seeds of `extractor` applied inside each seed."""
    x = np.arange(N)
    ax.set_axisbelow(True)
    ax.grid(axis="y", **S.GRID_KW)
    series, extents = [], []
    for m in METHODS:
        y, style = extractor(metric[m]), S.line_style(m)
        ax.plot(x, y, label=S.display_name(m), **style)
        with warnings.catch_warnings():  # fewer than two finite seeds has no spread
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(np.asarray(S.per_seed_stat(data, key, m, extractor), dtype=float), axis=0, ddof=1)
        ax.fill_between(x, y - sd, y + sd, color=style.get("color", "0.4"), alpha=S.BAND_ALPHA, lw=0, zorder=1)
        series.append(y)
        extents += [y - sd, y + sd]
    ax.set_ylim(*S.tight_ylim(series + extents, anchor_zero=anchor_zero))
    S.annotate_shortcut_band(ax, states)
    ax.set_xticks(x)
    ax.set_xticklabels(TICKS)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(-0.4, N - 0.6)
    ax.tick_params(axis="x", length=0)


def plot_trajectories(height: float = 3.2, out: str | None = None):
    """Per-task forgetting, adaptability and fairness. `height` in inches."""
    # key names the per-seed stack for the band, since panel (b) averages several cells per point
    col_specs = [
        (bal_acc, "bal_acc", f"Task-0 accuracy {UP}", "(a) Forgetting", False, lambda mat: mat[:N, 0].copy()),
        (bal_acc, "bal_acc", f"Avg. seen-task accuracy {UP}", "(b) Adaptability", False,
         lambda mat: np.array([np.nanmean(mat[t, :t + 1]) for t in range(N)])),
        (eo, "eo", f"Current-task {S.D_AP} {DN}", "(c) Fairness", True, lambda mat: np.diagonal(mat)[:N].copy()),
    ]
    fig, axes = plt.subplots(1, len(col_specs), figsize=(S.FIG_W, height), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.10, wspace=0.06)
    for ax, spec in zip(axes, col_specs):
        _draw_trajectory_panel(ax, *spec)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = (len(METHODS) + 1) // 2
    # matplotlib fills legend columns first; pad and reorder to read row by row
    pad = (-len(handles)) % ncol
    handles, labels = handles + [plt.Line2D([], [], alpha=0)] * pad, labels + [""] * pad
    order = [i for c in range(ncol) for i in range(c, len(handles), ncol)]
    # the band note goes on the legend, since a suptitle collides with the panel titles
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center", ncol=ncol,
               frameon=True, edgecolor="0.80", title=f"shaded: {S.spread_note(data)}", title_fontsize=6.5)
    S.save(fig, out or paths.SPURIOUS_FIGURES / "eo_dp_trajectory.pdf")


# ---- Pareto frontier ----

def plot_pareto():
    """pareto_frontier.pdf: final balanced accuracy vs accuracy-weighted AP and DP gaps."""
    fig, axes = plt.subplots(1, 2, figsize=(S.FIG_W, S.PARETO_HEIGHT_COL), constrained_layout=True)
    acc_vals = [S.final_row_mean(bal_acc_test[m]) for m in METHODS]
    acc_err = _errs(data_test, "bal_acc", METHODS, S.final_row_mean)
    for ax, (fair, key, sym) in zip(axes, [(eo_test, "eo", S.D_AP), (dp_test, "dp", S.D_DP)]):
        # accuracy weighting is nonlinear in the cells, so its spread is recomputed seed by seed
        fair_err = [S.seed_sd([S.acc_weighted_gap(a, g) for a, g in
                               zip(S.per_seed(data_test, "bal_acc", m), S.per_seed(data_test, key, m))]) for m in METHODS]
        S.draw_pareto_panel(ax, [S.acc_weighted_gap(bal_acc_test[m], fair[m]) for m in METHODS], acc_vals, METHODS,
                            f"{sym} $\\downarrow$", show_ylabel=(ax is axes[0]), fair_err=fair_err, acc_err=acc_err)
    S.pareto_legend(fig, METHODS, note=S.seed_note(data_test))
    _save(fig, "pareto_frontier.pdf")


# ---- Fairness-control sweeps ----

def _draw_tradeoff_panel(ax, rows, methods, metric, symbol, title):
    """One curve per method over the control multiplier k: markers sized by k, a black ring at the selected k = 1."""
    arms = []
    for method in methods:
        arm = sorted((r for r in rows if r["method"] == method), key=lambda r: float(r["scale"]))
        scale, x, y, xerr, yerr = (np.asarray([float(r[c]) for r in arm]) for c in
                                   ("scale", f"{metric}_mean", "bal_mean", f"{metric}_std", "bal_std"))
        style = S.line_style(method)
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", zorder=1, **S.ERRORBAR_KW)
        ax.plot(x, y, color=style["color"], ls=style["ls"], lw=style["lw"], zorder=2)
        sizes = 22 + 30 * scale / max(scale.max(), 1e-8)
        ax.scatter(x, y, s=sizes, marker=style["marker"], color=style["color"],
                   edgecolors=S.OURS_EDGE if method in S.OURS else "0.35", linewidths=0.7, zorder=3)
        selected = np.isclose(scale, 1.0)
        ax.scatter(x[selected], y[selected], s=sizes[selected] + 34, marker=style["marker"], facecolors="none",
                   edgecolors="black", linewidths=1.0, zorder=4)
        arms.append((x, y, xerr, yerr))
    x, y, xerr, yerr = (np.concatenate(parts) for parts in zip(*arms))
    xlo, xhi = S.tight_ylim(x, margin=0.12, anchor_zero=True, err=xerr)
    ax.set_xlim(max(0.0, xlo), xhi)
    ax.set_ylim(*S.tight_ylim(y, margin=0.12, err=yerr))
    ax.set_xlabel(f"{symbol} gap $\\downarrow$")
    ax.set_title(title)
    ax.grid(False)
    ax.annotate("ideal", xy=(0.03, 0.97), xycoords="axes fraction", ha="left", va="top", fontsize=7,
                style="italic", color="0.45")


def plot_tradeoff_strength():
    """tradeoff_strength.pdf: curves over the control multiplier, ±1 SD across seeds."""
    methods = ["fair_derpp", "fair_gem", "fsw"]
    with open(paths.SPURIOUS_AGG / "tradeoff_curves_agg.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    fig, axes = plt.subplots(1, 2, figsize=(S.FIG_W, 2.42), constrained_layout=True)
    for ax, panel in zip(axes, [("acc_parity", S.D_AP, "Accuracy parity"), ("eo", S.D_EO, "Equalized odds")]):
        _draw_tradeoff_panel(ax, rows, methods, *panel)
    axes[0].set_ylabel(r"Balanced accuracy $\uparrow$")
    styles = [S.line_style(m) for m in methods]
    handles = [Line2D([0], [0], color=s["color"], ls=s["ls"], lw=s["lw"], marker=s["marker"], markersize=5,
                      label=S.display_name(m)) for m, s in zip(methods, styles)] + [
        Line2D([0], [0], marker="o", ls="", markerfacecolor="0.45", markeredgecolor="black", markeredgewidth=1.0,
               markersize=6, label=r"ring: selected $k=1$"),
        Line2D([0], [0], marker="o", ls="", markerfacecolor="0.45", markeredgecolor="0.35", markersize=4,
               label=r"marker size: $k\uparrow$"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=True, edgecolor="0.80")
    _save(fig, "tradeoff_strength.pdf")


if __name__ == "__main__":
    plot_summary()
    plot_heatmaps()
    plot_trajectories()
    plot_pareto()
    plot_tradeoff_strength()
    print("Done. Figures written to results/figures/spurious/")
