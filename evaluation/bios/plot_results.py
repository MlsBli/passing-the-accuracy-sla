"""Bias in Bios figures into results/figures/bios/; gaps are accuracy-weighted so a forgotten task cannot look fair.

    python evaluation/bios/plot_results.py [--test | --retune | --retune-fair]
"""

import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea import plot_style as S

S.set_style()

# Summary and Pareto source: the deployed head (default), the retained-data head, or its fair variant.
FINAL_SRC = "retune_fair" if "--retune-fair" in sys.argv else "retune" if "--retune" in sys.argv else "test"
load = lambda stem: S.load_agg(paths.BIOS_AGG, stem)
data, data_test = load("results"), load(f"results_{FINAL_SRC}")
states = data["states"].tolist()
N = len(states)
bal_acc = data["bal_acc"].item()
bal_acc_test, eo_test, tpr_test, acc_parity_test, worst_group_test = (
    data_test[k].item() for k in ("bal_acc", "eo", "tpr", "acc_parity", "worst_group"))
TICKS = [S.task_tick(s) for s in states]
METHODS = S.METHODS["bios"]


def _save(fig, name):
    S.save(fig, paths.BIOS_FIGURES / name)


# ---- Summary bars ----

def _summary_panel(ax, vals, ylabel):
    x = np.arange(len(METHODS))
    ax.set_axisbelow(True)
    ax.grid(axis="y", **S.GRID_KW)
    bars = ax.bar(x, vals, color=S.method_colors(METHODS), width=S.BAR_WIDTH, zorder=2, edgecolor=S.BAR_EDGE,
                  linewidth=S.BAR_EDGE_W)
    S.mark_our_bars(bars, METHODS)
    ax.set_ylim(min(min(vals), 0.0), S.tight_ylim(vals, margin=0.25, anchor_zero=True)[1])  # floor stays at zero
    ax.axhline(vals[METHODS.index(S.ORACLE)], color="0.45", lw=0.9, ls="--", zorder=1, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([S.display_name(m) for m in METHODS], rotation=90, ha="center")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.6, len(METHODS) - 0.4)
    ax.margins(x=0.01)


def plot_summary():
    """summary_comparison_<source>.pdf, suffixed so eval_all.sh's three sources do not overwrite each other."""
    specs = [([S.final_row_mean(bal_acc_test[m]) for m in METHODS], r"Balanced accuracy $\uparrow$"),
             ([S.final_row_mean(worst_group_test[m]) for m in METHODS], r"Worst-group balanced accuracy $\uparrow$"),
             ([S.acc_weighted_gap(bal_acc_test[m], acc_parity_test[m]) for m in METHODS],
              r"Accuracy parity gap $\downarrow$")]
    fig, axes = plt.subplots(1, len(specs), figsize=(S.FIG_W, 3.5), squeeze=False, layout="constrained")
    for ax, (vals, ylabel) in zip(axes.flatten(), specs):
        _summary_panel(ax, vals, ylabel)
    fig.legend(handles=[
        mpatches.Patch(facecolor="white", edgecolor=S.OURS_EDGE, linewidth=0.9, label=f"{S.STAR} our methods (dark outline)"),
        Line2D([0], [0], color="0.45", lw=0.9, ls="--", label=r"$\dagger$ joint-training level"),
    ], loc="outside lower center", ncol=4, frameon=True, edgecolor="0.80")
    _save(fig, f"summary_comparison_{FINAL_SRC}.pdf")


# ---- Forgetting heatmaps ----

_LOWER_CELLS = [(t, e) for t in range(N) for e in range(t + 1)]


def _heatmap_panel(ax, m, norm):
    title = f"{S.display_name(m)} (avg {S.final_row_mean(bal_acc[m]):.2f})"
    return S.draw_heatmap(ax, bal_acc[m], norm, TICKS, title, lambda v: f"{v:.2f}", 8.0)


def plot_heatmaps():
    """forgetting_heatmaps.pdf: four methods per row, on one robust 5–95th-percentile Greens scale."""
    fig, axes = plt.subplots(3, 4, figsize=(S.FIG_W, S.FIG_W / 4 * 3 + 0.5 * 3), constrained_layout=True)
    axes_flat = axes.flatten()
    norm = S.heatmap_norm(np.concatenate([[bal_acc[m][t, e] for t, e in _LOWER_CELLS] for m in METHODS]))
    for ax, m in zip(axes_flat, METHODS):
        im = _heatmap_panel(ax, m, norm)
    for ax in axes_flat[len(METHODS):]:
        ax.set_visible(False)
    cbar = fig.colorbar(im, ax=axes_flat[:len(METHODS)].tolist(), fraction=0.020, pad=0.02)
    cbar.set_label("Balanced accuracy (greener = more accurate)", fontsize=8.0)
    cbar.outline.set_visible(False)
    _save(fig, "forgetting_heatmaps.pdf")


# ---- Deployed head vs retained-data head (head recency bias) ----

# (key, y label, stored metric, is accuracy); gaps are accuracy-weighted on both sides so a collapsed head
# cannot read as fairer.
_HEAD_PANELS = (
    ("bal",    r"Balanced accuracy $\uparrow$",             "bal_acc",     True),
    ("accpar", r"Accuracy parity gap $\downarrow$",         "acc_parity",  False),
    ("worst",  "Worst-group\nbalanced accuracy $\\uparrow$", "worst_group", True),
    ("tpr",    r"TPR gap $\downarrow$",                     "tpr",         False),
    ("dp",     r"Demographic parity gap $\downarrow$",      "dp",          False),
)


def _head_scores(head, field, is_acc):
    """Final-row score per method: the mean for an accuracy, the accuracy-weighted gap otherwise."""
    if is_acc:
        return [S.final_row_mean(head[field][m]) for m in METHODS]
    return [S.acc_weighted_gap(head["bal_acc"][m], head[field][m]) for m in METHODS]


def _render_head_vs_probe(panels, keys, outname):
    """Deployed head lighter, memory refit solid."""
    fig, axes = plt.subplots(1, len(keys), figsize=(S.FIG_W, 2.4), squeeze=False, layout="constrained")
    x, w = np.arange(len(METHODS)), S.BAR_PAIR_WIDTH
    for ax, k in zip(axes.flatten(), keys):
        ylabel, dep_vals, prb_vals = panels[k]
        ax.set_axisbelow(True)
        ax.grid(axis="y", **S.GRID_KW)
        b1 = ax.bar(x - w / 2, dep_vals, width=w, color=S.method_colors(METHODS), alpha=0.45, edgecolor="0.5",
                    linewidth=S.BAR_PAIR_EDGE_W)
        b2 = ax.bar(x + w / 2, prb_vals, width=w, color=S.method_colors(METHODS), alpha=1.0, edgecolor=S.BAR_EDGE,
                    linewidth=S.BAR_PAIR_EDGE_W)
        S.mark_our_bars(b1, METHODS)
        S.mark_our_bars(b2, METHODS)
        ax.set_xticks(x)
        ax.set_xticklabels([S.display_name(m) for m in METHODS], rotation=90, ha="center")
        ax.set_ylabel(ylabel)
    fig.legend(handles=[
        mpatches.Patch(facecolor="0.75", alpha=0.55, edgecolor="0.5", label="deployed head (lighter)"),
        mpatches.Patch(facecolor="0.45", alpha=1.0, edgecolor="0.35", label="memory-refit head (solid)"),
        mpatches.Patch(facecolor="white", edgecolor=S.OURS_EDGE, linewidth=0.9, label=f"{S.STAR} our methods (dark outline)"),
    ], loc="outside lower center", ncol=2, frameon=True, edgecolor="0.80")
    _save(fig, outname)


def plot_head_vs_probe():
    """head_vs_probe{,_appendix}.pdf: deployed head vs a head refit on retained data (recoverability, not encoder
    quality alone)."""
    dep, prb = ({field: npz[field].item() for _, _, field, _ in _HEAD_PANELS}
                for npz in (load("results_test"), load("results_retune")))
    panels = {key: (ylabel, _head_scores(dep, field, is_acc), _head_scores(prb, field, is_acc))
              for key, ylabel, field, is_acc in _HEAD_PANELS}
    _render_head_vs_probe(panels, ["bal", "accpar"], "head_vs_probe.pdf")
    _render_head_vs_probe(panels, ["worst", "tpr", "dp"], "head_vs_probe_appendix.pdf")


# ---- Gender leakage probe ----

def _audit_rows(name, **match):
    """Rows of results/audit/<name> matching `match`."""
    with open(paths.AUDIT / name, newline="") as fh:
        return [row for row in csv.DictReader(fh) if all(row.get(k) == v for k, v in match.items())]


def plot_leakage():
    """leakage.pdf: gender-probe accuracy and AUC of each method's representation, as seed means; 0.5 is fair,
    frozen BERT the baseline."""
    values = {}
    for row in _audit_rows("probe_diagnostics.csv", benchmark="bios", study="leakage"):
        values.setdefault((row["method"], row["metric"]), []).append(float(row["mean"]))
    mean = lambda m, metric: float(np.mean(values[(m, metric)]))
    x = np.arange(len(METHODS))
    fig, axes = plt.subplots(1, 2, figsize=(S.FIG_W, 3.2), layout="constrained")
    for ax, metric, ylabel in [(axes[0], "acc", r"Gender probe accuracy $\downarrow$"),
                               (axes[1], "auc", r"Gender probe AUC $\downarrow$")]:
        vals, base_v, chance = [mean(m, metric) for m in METHODS], mean("frozen_bert_input", metric), 0.5
        ax.set_axisbelow(True)
        ax.grid(axis="y", **S.GRID_KW)
        bars = ax.bar(x, vals, color=S.method_colors(METHODS), width=S.BAR_WIDTH, zorder=2, edgecolor=S.BAR_EDGE,
                      linewidth=S.BAR_EDGE_W)
        S.mark_our_bars(bars, METHODS)
        ax.axhline(chance, color="0.4", lw=0.9, ls=":", zorder=1, label="chance (fair ideal)")
        ax.axhline(base_v, color="0.45", lw=0.8, ls="--", zorder=1, label="frozen-BERT input (pre-training)")
        lo, hi = min(chance, min(vals), base_v), max(max(vals), base_v)
        ax.set_ylim(lo - 0.04 * (hi - lo + 1e-6), hi + 0.08 * (hi - lo + 1e-6))
        ax.set_xticks(x); ax.set_xticklabels([S.display_name(m) for m in METHODS], rotation=40, ha="right")
        ax.set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    _save(fig, "leakage.pdf")


# ---- Projection activation (appendix) ----

def plot_projection_diagnostics():
    """projection_diagnostics.pdf: how often g_safe . g_task < eps_t fires, and eps_t against the DRO disparity loss."""
    grouped = {}
    for row in _audit_rows("mechanism_diagnostics.csv", benchmark="bios"):
        grouped.setdefault((row["method"], int(row["task"])), []).append(row)
    proj_methods = ["fair_gem", "fair_derpp"]
    tasks = sorted(t for m, t in grouped if m == proj_methods[0])

    def series(m, key):
        """[len(tasks)] seed means of `key` for method m; NaN where every seed left it blank."""
        vals = ([float(r[key]) for r in grouped[(m, t)] if r.get(key, "") != ""] for t in tasks)
        return np.array([float(np.mean(v)) if v else np.nan for v in vals])

    xt, bw = np.arange(len(tasks)), 0.8 / len(proj_methods)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(S.FIG_W, 3.1), constrained_layout=True)
    for j, m in enumerate(proj_methods):
        off = (j - (len(proj_methods) - 1) / 2) * bw
        axL.bar(xt + off, 100 * series(m, "safety_proj_rate"), width=bw, color=S.METHOD_COLORS[m], edgecolor=S.OURS_EDGE,
                linewidth=0.6, zorder=2, label=f"{S.display_name(m)} — safety")
        if m == "fair_gem":  # Fair-DER++ has no memory projection
            axL.bar(xt + off, 100 * series(m, "mem_proj_rate"), width=bw, color=S.METHOD_COLORS[m], alpha=0.35,
                    edgecolor=S.OURS_EDGE, linewidth=0.6, zorder=1, label=f"{S.display_name(m)} — memory (light)")
    axL.set_xticks(xt); axL.set_xticklabels([f"T{t}" for t in tasks])
    axL.set_xlabel("Training task")
    axL.set_ylabel("Projection firing rate (%)")
    axL.set_title("(a) How often the constraint fires")
    axL.set_ylim(0, 100)
    axL.grid(axis="y", **S.GRID_KW); axL.set_axisbelow(True)
    axL.legend(fontsize=6.5, loc="upper left")

    ax2 = axR.twinx()
    for m in proj_methods:
        axR.plot(xt, series(m, "mean_eps_t"), color=S.METHOD_COLORS[m], lw=1.8, ls="-", marker="o", ms=3,
                 label=f"{S.display_name(m)} — $\\varepsilon_t$")
        ax2.plot(xt, series(m, "mean_dro_loss"), color=S.METHOD_COLORS[m], lw=1.4, ls="--", marker="^", ms=3, alpha=0.8)
    axR.set_xticks(xt); axR.set_xticklabels([f"T{t}" for t in tasks])
    axR.set_xlabel("Training task")
    axR.set_ylabel(r"Dynamic margin $\varepsilon_t$ (solid)")
    ax2.set_ylabel(r"DRO disparity loss (dashed)")
    axR.set_title("(b) Margin tracks group disparity")
    axR.grid(axis="y", **S.GRID_KW); axR.set_axisbelow(True)
    axR.legend(fontsize=6.5, loc="lower right")
    _save(fig, "projection_diagnostics.pdf")


# ---- Pareto frontier ----

def plot_pareto():
    """pareto_frontier_<source>.pdf: balanced accuracy vs AP and TPR gaps; EO is omitted, as on 25 classes it
    collapses onto TPR."""
    fair_metrics = [("Acc. parity", acc_parity_test), ("TPR gap", tpr_test)]
    fig, axes = plt.subplots(1, len(fair_metrics), figsize=(S.FIG_W, S.PARETO_HEIGHT_COL), constrained_layout=True)
    acc_vals = [S.final_row_mean(bal_acc_test[m]) for m in METHODS]
    for ax, (short, fair) in zip(axes, fair_metrics):
        S.draw_pareto_panel(ax, [S.acc_weighted_gap(bal_acc_test[m], fair[m]) for m in METHODS], acc_vals, METHODS,
                          f"{short} $\\downarrow$", show_ylabel=(ax is axes[0]),
                            markers=S.BIOS_MARKERS)
    S.pareto_legend(fig, METHODS, markers=S.BIOS_MARKERS)
    _save(fig, f"pareto_frontier_{FINAL_SRC}.pdf")


if __name__ == "__main__":
    plot_summary()
    plot_heatmaps()
    plot_pareto()
    plot_head_vs_probe()
    plot_leakage()
    plot_projection_diagnostics()
    print("Done. Figures written to results/figures/bios/")
