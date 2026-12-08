"""Figure style shared by both suites: rcParams, palette, seed-spread helpers, bar and Pareto renderers.
Import via evaluation/<suite>/plot_style.py and call set_style() once. Blue always means our methods."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


# ── Symbols (math text, so they render in any font) ─────────────────────────────
STAR   = r"$\star$"      # our methods
DAGGER = r"$\dagger$"    # oracle / upper bound
# Headline metric: accuracy-parity gap (max − min group balanced accuracy), never labeled EO; EO is `eo_true`.
D_AP   = r"$\Delta_{\mathrm{AP}}$"
D_EO   = r"$\Delta_{\mathrm{EO}}$"
D_DP   = r"$\Delta_{\mathrm{DP}}$"


# ── Global rcParams ────────────────────────────────────────────────────────────

def set_style():
    """Apply the shared rcParams, sized for the single-column NeurIPS 2026 layout."""
    plt.rcParams.update({
        # Times to match the paper body; STIX math is metrically compatible.
        "font.family":          "serif",
        "font.serif":           ["Times New Roman", "Times", "STIX Two Text",
                                 "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset":     "stix",
        "mathtext.rm":          "Times New Roman",
        "mathtext.it":          "Times New Roman:italic",
        "mathtext.bf":          "Times New Roman:bold",
        # Figures are drawn at their placed width, so these point sizes render 1:1 in the PDF.
        "font.size":            8.0,
        "axes.labelsize":       8.0,
        "axes.titlesize":       8.0,
        "xtick.labelsize":      7.0,
        "ytick.labelsize":      7.0,
        "legend.fontsize":      7.0,
        "figure.titlesize":     8.0,
        "axes.titleweight":     "regular",
        "axes.titlepad":        5.0,
        "axes.labelpad":        3.0,
        # Open frame: only the two axes we read.
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        "axes.linewidth":       0.6,
        "axes.edgecolor":       "#333333",
        "axes.labelcolor":      "black",
        "text.color":           "black",
        "xtick.color":          "black",
        "ytick.color":          "black",
        "xtick.labelcolor":     "black",
        "ytick.labelcolor":     "black",
        "xtick.direction":      "out",
        "ytick.direction":      "out",
        "xtick.major.size":     3.0,
        "ytick.major.size":     3.0,
        "xtick.major.width":    0.6,
        "ytick.major.width":    0.6,
        "lines.linewidth":      1.2,
        "lines.markeredgewidth": 0.0,
        "lines.solid_capstyle": "round",
        "patch.linewidth":      0.0,
        "legend.frameon":       False,
        "legend.edgecolor":     "0.80",
        "legend.framealpha":    1.0,
        "legend.fancybox":      False,
        "legend.borderpad":     0.5,
        "legend.labelspacing":  0.35,
        "legend.handlelength":  1.8,
        "legend.columnspacing": 1.4,
        "figure.facecolor":     "white",
        "savefig.facecolor":    "white",
        "figure.dpi":           110,
        "savefig.dpi":          400,
        # No tight bbox: exact figsize fills the placement width; legends sit inside the canvas.
        "savefig.bbox":         None,
        "savefig.pad_inches":   0.0,
        "pdf.fonttype":         42,   # TrueType, so text stays searchable
        "ps.fonttype":          42,
    })


GRID_KW = dict(color="#E6E6E6", linestyle="-", linewidth=0.5, zorder=0)

FIG_W = 5.5  # NeurIPS 2026's single text block; every figure is drawn at this width


# ── Sequential color ramps ─────────────────────────────────────────────────────
CMAP_ACC  = plt.get_cmap("Greens")   # white → green : accuracy


def heatmap_norm(values):
    """Normalize over the 5th–95th percentile, for accuracy heat-maps."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return Normalize(vmin=np.percentile(finite, 5),
                     vmax=np.percentile(finite, 95))


# ── Categorical palette for line plots (method = visual channel) ───────────────
# Print-safe and color-blind-friendly; only our methods are blue. "derpp" is Bias in Bios's key for "der_pp".
METHOD_COLORS = {
    "joint_retrain":  "#4D4D4D",   # oracle reference, drawn dashed
    "finetune":       "#C44E52",
    "der_pp":         "#DD8452",
    "derpp":          "#DD8452",
    "agem":           "#8172B3",
    "group_dro":      "#DA8BC3",
    "fairl":          "#937860",
    "fsw":            "#2A9D8F",
    "fair_gem":       "#5A8FD0",
    "fair_derpp":     "#1F4E9C",
}


def method_colors(methods):
    return [METHOD_COLORS[m] for m in methods]

OURS   = {"fair_gem", "fair_derpp"}
ORACLE = "joint_retrain"
# Paper legend order; Bias in Bios keys DER++ as "derpp".
METHODS = {"spurious": ["joint_retrain", "finetune", "agem", "der_pp", "group_dro", "fairl", "fsw", "fair_gem", "fair_derpp"],
           "bios": ["joint_retrain", "finetune", "agem", "derpp", "group_dro", "fairl", "fsw", "fair_gem", "fair_derpp"]}


def load_agg(agg_dir, stem):
    """<agg_dir>/<stem>_agg.npz, the cross-seed aggregate a suite's aggregate.py writes."""
    return np.load(Path(agg_dir) / f"{stem}_agg.npz", allow_pickle=True)


def save(fig, path, **kw):
    """Write fig to path (creating its folder) and close it."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, **kw)
    plt.close(fig)
    print(f"Saved {path}")


def final_row_mean(mat):
    """Mean over tasks of the final row of `mat: [T, T]`, the model after the last task."""
    return float(np.nanmean(mat[-1]))


def acc_weighted_gap(acc_mat, fair_mat):
    """Final-row gap weighted by each task's final accuracy (clipped at 0), so a collapsed prediction cannot
    score as fair; unweighted when nothing is retained."""
    accs, gaps = acc_mat[-1], fair_mat[-1]
    mask = np.isfinite(accs) & np.isfinite(gaps)
    w = np.clip(accs[mask], 0, None)
    return float(np.mean(gaps[mask])) if w.sum() < 1e-8 else float(np.average(gaps[mask], weights=w))


def draw_heatmap(ax, mat, norm, ticks, title, cell_fmt, fontsize):
    """Seen-task accuracies of `mat: [T, T]` (lower triangle) with each cell printed; returns the image."""
    n = len(ticks)
    mat = np.where(np.tri(n, dtype=bool), mat, np.nan)
    im = ax.imshow(mat, norm=norm, cmap=CMAP_ACC, aspect="equal")
    for t, e in ((t, e) for t in range(n) for e in range(t + 1)):
        v = mat[t, e]
        ax.text(e, t, cell_fmt(v), ha="center", va="center", fontsize=fontsize,
                color="white" if norm(v) > 0.6 else "0.15")
    ax.set_xticks(range(n)); ax.set_xticklabels(ticks)
    ax.set_yticks(range(n)); ax.set_yticklabels(ticks)
    ax.set_ylabel("after training on", fontsize=8.0)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=8.0)
    return im

# Bare method names; display_name adds the symbols.
_NAMES = {
    "joint_retrain":  "Joint retrain",
    "finetune":       "Fine-tune",
    "agem":           "A-GEM",
    "der_pp":         "DER++",
    "derpp":          "DER++",
    "group_dro":      "GroupDRO",
    "fairl":          "FaIRL-insp.",
    "fsw":            "FSW",
    "fair_gem":       "FAIR-GEM",
    "fair_derpp":     "Fair-DER++",
}


def display_name(method, mark=True):
    name = _NAMES.get(method, method)
    if not mark:
        return name
    if method in OURS:
        return f"{name} {STAR}"
    if method == ORACLE:
        return f"{name} {DAGGER}"
    return name


def line_style(method):
    """Per-method color, marker and dash, so lines separate without relying on hue."""
    # Thin strokes for single-column placement; ours only slightly heavier.
    base = dict(color=METHOD_COLORS.get(method, "0.4"),
                marker="o", ms=3.0, lw=1.2, ls="-", zorder=2)
    if method == ORACLE:
        base.update(marker="s", ms=2.8, lw=1.1, ls="--")
    if method == "agem":
        base.update(ls=(0, (5, 1)), marker="P")
    if method in ("der_pp", "derpp"):
        base.update(ls=(0, (3, 1, 1, 1)), marker="h")
    if method == "group_dro":
        base.update(ls="-.", marker="D", ms=2.4)
    if method == "fairl":
        base.update(ls=":", marker="X")
    if method == "fsw":
        base.update(ls=(0, (1, 1)), marker="v")
    if method == "fair_gem":
        base.update(lw=1.8, ms=3.6, zorder=3)
    if method == "fair_derpp":
        base.update(lw=1.8, ms=3.6, ls="--", marker="^", zorder=3)
    return base


# ── State / task-label parsing (both schema versions) ───────────────────────────

def parse_state(s):
    """'task_2__legit=1.5__shortcut=3.0' → (idx_str, legit_or_None, shortcut)."""
    idx = s.split("__")[0].replace("task_", "")
    shortcut, legit = 0.0, None
    for part in s.split("__"):
        if part.startswith("shortcut="):
            shortcut = float(part.split("=")[1])
        elif part.startswith("legit="):
            legit = float(part.split("=")[1])
    return idx, legit, shortcut


def task_tick(s):
    """Task tick label, e.g. 'T2'."""
    return f"T{parse_state(s)[0]}"



def annotate_shortcut_band(ax, states):
    """Shade, in neutral gray, the tasks where the shortcut dominates the legitimate signal (else the peak shortcut)."""
    parsed = [parse_state(s) for s in states]
    idxs = [i for i, (_, legit, sc) in enumerate(parsed) if legit is not None and sc > legit]
    label = "shortcut\ndominates"
    if not idxs:
        mx = max(p[2] for p in parsed)
        idxs, label = [i for i, p in enumerate(parsed) if p[2] >= mx], f"peak shortcut\n(s={mx:g})"
    lo, hi = min(idxs) - 0.45, max(idxs) + 0.45
    ax.axvspan(lo, hi, color="0.55", alpha=0.10, zorder=0, linewidth=0)
    ylo, yhi = ax.get_ylim()
    ax.text((lo + hi) / 2, yhi - (yhi - ylo) * 0.03, label,
            ha="center", va="top", fontsize=6.5, color="0.40")


def tight_ylim(values, margin=0.22, anchor_zero=False, err=None):
    """Axis limits over values, or over values ± err so error bars aren't clipped."""
    v = np.asarray(np.ravel(values), dtype=float)
    if err is not None:
        e = np.asarray(np.ravel(err), dtype=float)
        e = np.where(np.isfinite(e), e, 0.0)
        v = np.concatenate([v - e, v + e])
    v = v[np.isfinite(v)]
    if not v.size:
        return 0.0, 1.0
    lo, hi = v.min(), v.max()
    if anchor_zero:
        lo = min(lo, 0.0)
    span = (hi - lo) if (hi - lo) > 1e-9 else abs(hi) * 0.2 + 0.01
    return lo - margin * span, hi + margin * span


# ── Seed spread / error bars (shared by every figure) ──────────────────────────
# Error bars: ±1 sample SD (ddof=1) across seeds of the plotted statistic, matching the CSVs' _std.
# Compute the statistic within each seed; pooling per-cell SDs is wrong, since cells within a run correlate.
ERRORBAR_KW = dict(ecolor="0.25", elinewidth=0.7, capsize=1.5, capthick=0.7)
BAND_ALPHA  = 0.13               # shaded +/-1 SD band on trajectory plots


def seed_sd(values):
    """Sample SD (ddof=1) across seeds; NaN for fewer than two finite values."""
    v = np.asarray([x for x in np.ravel(values) if np.isfinite(x)], dtype=float)
    return float(np.std(v, ddof=1)) if v.size > 1 else float("nan")


def per_seed(data, key, method):
    """The [n_seeds, T, T] stack for one metric and method, or None, so callers draw no error bar."""
    name = f"{key}__{method}__per_seed"
    return data[name] if name in data.files else None


def per_seed_stat(data, key, method, fn):
    stack = per_seed(data, key, method)
    return None if stack is None else [fn(m) for m in stack]


def seed_sd_of(data, key, method, fn):
    """SD across seeds of fn evaluated within each seed; NaN if unknown."""
    vals = per_seed_stat(data, key, method, fn)
    return float("nan") if vals is None else seed_sd(vals)


def spread_note(data):
    n = int(np.size(data["seeds"])) if "seeds" in data.files else 0
    return (f"$\\pm$1 SD across {n} seeds" if n > 1
            else "$\\pm$1 SD across seeds")


def seed_note(data):
    return f"error bars: {spread_note(data)}"


OURS_EDGE   = "#0B2545"          # dark-navy edge marks our methods

# ── Bar styling (shared by every bar chart) ─────────────────────────────────────
BAR_WIDTH        = 0.72      # one bar per method
BAR_PAIR_WIDTH   = 0.40      # each bar of a grouped pair
BAR_EDGE         = "0.35"
BAR_EDGE_W       = 0.6
BAR_PAIR_EDGE_W  = 0.5       # grouped/secondary bars


def mark_our_bars(bars, methods):
    """Give our methods' bars the dark-navy edge; use on every bar chart."""
    for b in (b for b, m in zip(bars, methods) if m in OURS):
        b.set_edgecolor(OURS_EDGE)
        b.set_linewidth(1.1)


# Scatter markers, matching line_style.
MARKERS = {
    "joint_retrain":  "s",
    "finetune":       "o",
    "agem":           "P",
    "derpp":          "h",
    "der_pp":         "h",
    "group_dro":      "D",
    "fairl":          "X",
    "fair_gem":       "o",
    "fair_derpp":     "^",
}
BIOS_MARKERS = {**MARKERS, "fsw": "v"}  # Spurious Shift's figures draw FSW as the default "o"


# ── Shared Pareto rendering ─────────────────────────────────────────────────────
# Both suites' Pareto figures use these; only the x metric and width are passed in.
PARETO_HEIGHT_COL  = 2.28     # inches
_PARETO_S      = {"ours": 58, "oracle": 46, "base": 30}   # marker areas
_PARETO_LW     = {"ours": 1.1, "oracle": 0.9, "base": 0.5}


def pareto_frontier(points):
    """Indices of the Pareto-optimal points (lower x, higher y)."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    front, best_y = [], -np.inf
    for i in order:
        if points[i][1] >= best_y:
            front.append(i)
            best_y = points[i][1]
    return front


def draw_pareto_panel(ax, fair_vals, acc_vals, methods, xlabel, show_ylabel=True,
                      fair_err=None, acc_err=None, markers=MARKERS):
    """One Pareto panel: no grid, dashed frontier over the means (oracle excluded), optional ±1 SD
    fair_err/acc_err under the markers; `markers` maps method → marker ("o" default)."""
    ax.set_axisbelow(True)
    ax.grid(False)
    # The oracle is drawn but not on the frontier.
    cand = [(fair_vals[i], acc_vals[i]) for i, m in enumerate(methods)
            if m != ORACLE]
    fpts = sorted([cand[j] for j in pareto_frontier(cand)], key=lambda p: p[0])
    ax.plot([p[0] for p in fpts], [p[1] for p in fpts],
            color="0.55", ls=(0, (4, 3)), lw=1.1, zorder=1)
    ax.annotate("ideal", xy=(0.03, 0.97), xycoords="axes fraction",
                ha="left", va="top", fontsize=7, style="italic", color="0.45")
    if fair_err is not None or acc_err is not None:
        _clean = lambda e: (None if e is None else
                            np.where(np.isfinite(np.asarray(e, dtype=float)),
                                     np.asarray(e, dtype=float), 0.0))
        ax.errorbar(fair_vals, acc_vals,
                    xerr=_clean(fair_err), yerr=_clean(acc_err),
                    fmt="none", zorder=2, **ERRORBAR_KW)
    for i, m in enumerate(methods):
        io, ic = (m in OURS), (m == ORACLE)
        kind = "ours" if io else ("oracle" if ic else "base")
        ax.scatter(fair_vals[i], acc_vals[i],
                   color=METHOD_COLORS.get(m, "0.4"), marker=markers.get(m, "o"),
                   s=_PARETO_S[kind],
                   edgecolors=OURS_EDGE if io else ("0.25" if ic else "0.45"),
                   linewidths=_PARETO_LW[kind], alpha=0.8, zorder=4 if io else 3)
    ax.set_ylim(bottom=0.5)
    ax.set_xlabel(xlabel)
    if show_ylabel:
        ax.set_ylabel(r"Balanced accuracy $\uparrow$")


def pareto_legend(fig, methods, note=None, markers=MARKERS):
    """Two-row Pareto legend inside the canvas; `note` names the error-bar interval."""
    def _mk(m):
        return Line2D([0], [0], marker=markers.get(m, "o"), ls="",
                      markerfacecolor=METHOD_COLORS.get(m, "0.4"),
                      markeredgecolor=OURS_EDGE if m in OURS else "0.3",
                      markeredgewidth=1.0, markersize=6, label=display_name(m))
    handles = ([Line2D([0], [0], color="0.55", ls=(0, (4, 3)), lw=1.1,
                       label="Frontier")] + [_mk(m) for m in methods])
    fig.legend(handles=handles, loc="outside lower center", ncol=5,
               frameon=True, edgecolor="0.80",
               columnspacing=0.8, handletextpad=0.2, fontsize=7.0,
               title=note, title_fontsize=6.5)
