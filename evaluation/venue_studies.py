"""venue_studies.py — post-hoc studies over the frozen artifacts.

Five studies, none of which retrains anything. Each reads the tracked per-seed
matrices and writes a row-per-finding CSV plus LaTeX macros consumed by the
venue manuscripts.

  E1  paired permutation tests over seeds (exact, two-sided)
  E2  equal-accuracy comparison of FSW against the projection methods
  E3  the collapsed-head fairness artifact, as coordinates for a scatter
  E4  accuracy-monitor simulation: when would a utility monitor have fired?
  E5  cost of each unit of disparity reduction
  E6  readout concordance vs. encoder plasticity (frozen vs. fine-tuned arm)

Usage:
    python evaluation/venue_studies.py            # write venue_studies.csv + macros
    python evaluation/venue_studies.py --check    # regenerate and diff
"""

from __future__ import annotations

import csv
import difflib
import io
import itertools
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import (AUDIT, BIOS_AGG, BIOS_DIAG, BIOS_FROZEN_AGG, PAPER, ROOT, SPURIOUS_AGG,
                        SPURIOUS_DIAG, SPURIOUS_CONTROLS, STUDIES)

OUT_CSV = STUDIES / "venue_studies.csv"
OUT_TEX = PAPER / "studies.tex"

OURS = ("fair_gem", "fair_derpp")


def _final_row_mean(matrix: np.ndarray) -> float:
    m = np.asarray(matrix, dtype=float)
    return float(np.nanmean(m[m.shape[0] - 1, : m.shape[0]]))


def _per_seed(agg, key: str, method: str) -> np.ndarray:
    """Seed-level value of the reported statistic (final-row mean)."""
    stack = np.asarray(agg[f"{key}__{method}__per_seed"], dtype=float)
    return np.array([_final_row_mean(s) for s in stack])


# --------------------------------------------------------------------------
# E1 — exact paired permutation test
# --------------------------------------------------------------------------
def paired_permutation(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """Exact two-sided paired permutation test on the mean difference.

    Enumerates all 2^n sign flips of the paired differences, so the p-value is
    exact rather than sampled. With n seeds the smallest attainable p-value is
    2/2^n -- report it alongside so the floor is visible.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    observed = float(d.mean())
    count = 0
    for signs in itertools.product([1, -1], repeat=n):
        if abs(float((d * np.array(signs)).mean())) >= abs(observed) - 1e-12:
            count += 1
    return observed, count / (2 ** n), n


def _perm_row(bench: str, subject: str, label: str, diff: float, p: float, n: int,
              verdict: str) -> dict:
    """One E1 CSV row: the paired mean difference, its exact p-value, and the p-value
    floor at n seeds ahead of the verdict."""
    return {"study": "E1_permutation", "benchmark": bench, "subject": subject, "metric": label,
            "value": f"{diff:.4f}", "p_value": f"{p:.4f}", "n": n,
            "note": f"floor={2 / 2 ** n:.4f}; {verdict}"}


def _perm_macros(stem: str, p: float, diff: float, macros: list[str]) -> None:
    """\\Perm<stem>P, the exact p-value, and \\Perm<stem>D, the absolute mean difference."""
    macros.append(f"\\newcommand{{\\Perm{stem}P}}{{{p:.3f}}}")
    macros.append(f"\\newcommand{{\\Perm{stem}D}}{{{abs(diff):.3f}}}")


def study_e1(rows: list[dict], macros: list[str]) -> None:
    """E1: the exact paired permutation test of each projection method against its
    replay backbone on Spurious Shift, per metric, with the attainable p-value floor."""
    agg = np.load(SPURIOUS_AGG / "results_agg.npz", allow_pickle=True)
    # Each of our methods against its own backbone -- the comparison the paper
    # actually makes. Fairness gaps are "lower is better".
    pairs = [("fair_gem", "agem"), ("fair_derpp", "der_pp")]
    metrics = [("eo", "AccParity", "down"), ("eo_true", "EO", "down"),
               ("bal_acc", "BalAcc", "up"), ("worst_group", "WorstGroup", "up")]
    for (ours, backbone), (key, label, direction) in itertools.product(pairs, metrics):
        diff, p, n = paired_permutation(_per_seed(agg, key, ours), _per_seed(agg, key, backbone))
        better = (diff < 0) if direction == "down" else (diff > 0)
        rows.append(_perm_row("spurious", f"{ours}_vs_{backbone}", label, diff, p, n,
                              "favours ours" if better else "favours backbone"))
        tag = "Fairgem" if ours == "fair_gem" else "Fairderpp"
        _perm_macros(f"{tag}{label}", p, diff, macros)
    _e1_sgd_vs_fsw(agg, rows, macros)
    _e1_floors(agg, pairs, macros)


def _e1_sgd_vs_fsw(agg, rows: list[dict], macros: list[str]) -> None:
    """FAIR-GEM-SGD against FSW on the AP gap, when the ablation aggregate holds the SGD arm."""
    # Tested rather than called "numerically close ... within the observed seed
    # variation": declining to test a comparison invites the reading that the
    # test was unfavourable, and the paired per-seed data is tracked (the SGD arm
    # in results_ablations_agg.npz, FSW in the main aggregate, both over the same
    # ten seeds).
    abl_path = SPURIOUS_AGG / "results_ablations_agg.npz"
    if not abl_path.exists():
        return
    abl = np.load(abl_path, allow_pickle=True)
    key = "eo"          # on Spurious this array is the accuracy-parity gap
    if f"{key}__fair_gem_sgd_proj__per_seed" not in abl.files:
        return
    diff, p, n = paired_permutation(_per_seed(abl, key, "fair_gem_sgd_proj"), _per_seed(agg, key, "fsw"))
    rows.append(_perm_row("spurious", "fair_gem_sgd_vs_fsw", "AccParity", diff, p, n,
                          f"{'indistinguishable' if p >= 0.05 else 'distinguishable'} at 0.05"))
    _perm_macros("SgdFswAP", p, diff, macros)


def _e1_floors(agg, pairs: list[tuple[str, str]], macros: list[str]) -> None:
    """The p-value floor at this seed budget and at three and five seeds, and a bound on
    how far the pairs' AP effects moved when the budget grew past five seeds."""
    # The attainable floor depends on the seed budget, so derive it rather than
    # hardcoding: this paper's own campaign moved from five seeds to ten, and a
    # stale floor would understate what the tests can now establish.
    n_used = len(_per_seed(agg, "eo", "der_pp"))
    macros.append(f"\\newcommand{{\\PermNSeeds}}{{{n_used}}}")
    macros.append(f"\\newcommand{{\\PermFloor}}{{{2 / 2 ** n_used:.4f}}}")
    # Budgets common in this literature, for the argument that they cannot reach
    # conventional significance however large the effect.
    for n, tag in ((3, "Three"), (5, "Five")):
        macros.append(f"\\newcommand{{\\PermFloor{tag}}}{{{2 / 2 ** n:.3f}}}")
    # How much the effect estimates moved when the budget grew. TAE argues the
    # extra seeds bought power rather than a different answer, so the bound on
    # that shift is a claim and needs to come from the data.
    if n_used <= 5:
        return
    shifts = []
    for ours, backbone in pairs:
        a5 = _per_seed(agg, "eo", ours)[:5] - _per_seed(agg, "eo", backbone)[:5]
        aN = _per_seed(agg, "eo", ours) - _per_seed(agg, "eo", backbone)
        shifts.append(abs(float(aN.mean()) - float(a5.mean())))
    # Round up to a clean bound so the prose reads as a bound, not a value.
    bound = math.ceil(max(shifts) * 1000) / 1000
    macros.append(f"\\newcommand{{\\PermEffectShift}}{{{bound:.3f}}}")


# --------------------------------------------------------------------------
# E1b - the same exact permutation test on Bias in Bios
#
# BIOS moved from three seeds to ten for exactly the reason E1 states: at n=3
# the attainable floor is 0.250, so no comparison reaches p<0.05 however large
# the effect. Reporting the same test on the second benchmark keeps the
# uncertainty finding from resting on one dataset.
#
# The npz metric KEY differs between benchmarks: Spurious Shift stores accuracy
# parity under `eo` and equalized odds under `eo_true`, while BIOS stores
# equalized odds under `eo` and accuracy parity under `acc_parity`. The key list
# is therefore written per benchmark -- sharing one would silently relabel every
# BIOS row as the wrong metric.
# --------------------------------------------------------------------------
def study_e1_bios(rows: list[dict], macros: list[str]) -> None:
    """E1b: E1's exact permutation test on Bias in Bios."""
    path = BIOS_AGG / "results_agg.npz"
    if not path.exists():
        return
    agg = np.load(path, allow_pickle=True)
    if "bal_acc__agem__per_seed" not in agg.files:
        # Aggregate predates per-seed retention (evaluation/bios/aggregate.py).
        # Emit nothing rather than a wrong number.
        return
    pairs = [("fair_gem", "agem"), ("fair_derpp", "derpp")]
    metrics = [("acc_parity", "AccParity", "down"), ("eo", "EO", "down"),
               ("bal_acc", "BalAcc", "up"), ("worst_group", "WorstGroup", "up")]
    for (ours, backbone), (key, label, direction) in itertools.product(pairs, metrics):
        if f"{key}__{ours}__per_seed" not in agg.files:
            continue
        a = _per_seed(agg, key, ours)
        b = _per_seed(agg, key, backbone)
        diff, p, n = paired_permutation(a, b)
        better = (diff < 0) if direction == "down" else (diff > 0)
        rows.append(_perm_row("bios", f"{ours}_vs_{backbone}", label, diff, p, n,
                              "favours ours" if better else "favours backbone"))
        tag = "Fairgem" if ours == "fair_gem" else "Fairderpp"
        _perm_macros(f"Bios{tag}{label}", p, diff, macros)
        if label == "EO":
            # How many seeds lean the backbone's way, so the text can say
            # "k of n" instead of implying the seeds are unanimous.
            worse = int(((a - b) > 0).sum() if direction == "down"
                        else ((a - b) < 0).sum())
            macros.append(f"\\newcommand{{\\PermBios{tag}{label}NWorse}}{{{worse}}}")
    n_used = len(_per_seed(agg, "bal_acc", "agem"))
    macros.append(f"\\newcommand{{\\PermNSeedsBios}}{{{n_used}}}")
    macros.append(f"\\newcommand{{\\PermFloorBios}}{{{2 / 2 ** n_used:.4f}}}")


# --------------------------------------------------------------------------
# E1c - multiplicity
#
# E1 and E1b together run a family of exact tests, and a p-value read as
# "1 chance in 100" is only that when it is the one test performed. Neither
# section corrected for the number of comparisons, which is a gap in a paper
# whose own contribution is that the attainable p-value has to be reported
# alongside the p-value obtained.
#
# Holm-Bonferroni rather than plain Bonferroni: it controls the same family-wise
# error rate, is uniformly at least as powerful, and needs no independence
# assumption -- which matters here, because these metrics are computed from the
# same predictions on the same seeds and are strongly dependent. Under
# dependence Holm is conservative, so a result that survives it survives.
#
# Two families are reported, and deliberately both. Per benchmark is the
# defensible unit (one set of hypotheses about the same methods on the same
# sequence); the pooled figure over every test in the campaign is the most
# hostile reading available, and reporting only the partition that helps is the
# move this paper exists to criticise.
#
# The interaction with the floor is the part worth having. The smallest
# attainable *corrected* p-value is m * 2/2^n for m tests at n paired seeds, so
# the seed budget a design needs is a function of how many comparisons it makes.
# That is a sharpening of E1's arithmetic, not a caveat on it.
# --------------------------------------------------------------------------
def _holm(ps: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    out = [0.0] * len(ps)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[idx]))
        out[idx] = running
    return out


def study_e1_multiplicity(rows: list[dict], macros: list[str]) -> None:
    """E1c: Holm-corrected p-values across the union of E1 and E1b's tests."""
    perm = [r for r in rows if r["study"] == "E1_permutation"]
    if not perm:
        return

    pooled_adj = _holm([float(r["p_value"]) for r in perm])
    per_family: dict[str, list[int]] = {}
    for i, r in enumerate(perm):
        per_family.setdefault(r["benchmark"], []).append(i)
    family_adj = _holm_by_family(perm, per_family)

    for i, r in enumerate(perm):
        r["p_holm_family"] = f"{family_adj[i]:.4f}"
        r["p_holm_pooled"] = f"{pooled_adj[i]:.4f}"

    macros.append("% --- E1c: multiplicity over the exact-permutation family ---")
    macros.append(f"\\newcommand{{\\PermNTests}}{{{len(perm)}}}")
    _e1c_floors(perm, per_family, macros)
    _e1c_quoted(perm, family_adj, pooled_adj, macros)
    _e1c_sig_counts(perm, per_family, family_adj, macros)
    macros.append("")


def _holm_by_family(perm: list[dict], per_family: dict[str, list[int]]) -> list[float]:
    """Holm-adjusted p-values within each benchmark's family, in perm's order."""
    family_adj = [0.0] * len(perm)
    for idxs in per_family.values():
        adj = _holm([float(perm[i]["p_value"]) for i in idxs])
        for slot, i in enumerate(idxs):
            family_adj[i] = adj[slot]
    return family_adj


def _e1c_floors(perm: list[dict], per_family: dict[str, list[int]], macros: list[str]) -> None:
    """Per benchmark: the family size and its Holm-corrected p-value floor, at this
    benchmark's seed budget and at three and five seeds."""
    for bench, idxs in sorted(per_family.items()):
        tag = "Spurious" if bench == "spurious" else "Bios"
        macros.append(f"\\newcommand{{\\PermNTests{tag}}}{{{len(idxs)}}}")
        # The corrected floor: what the smallest possible p-value becomes once
        # the family size is accounted for. This is the number that tells a
        # reader whether the design could have returned a significant result.
        n = int(perm[idxs[0]]["n"])
        macros.append(
            f"\\newcommand{{\\PermFloorHolm{tag}}}"
            f"{{{min(1.0, len(idxs) * 2 / 2 ** n):.3f}}}")
        # And at the budgets this literature actually uses, for the same family
        # size -- where the corrected floor exceeds 1 and no corrected result is
        # available at all.
        for nb, nbtag in ((3, "Three"), (5, "Five")):
            macros.append(
                f"\\newcommand{{\\PermFloorHolm{tag}{nbtag}}}"
                f"{{{min(1.0, len(idxs) * 2 / 2 ** nb):.2f}}}")


def _e1c_quoted(perm: list[dict], family_adj: list[float], pooled_adj: list[float],
                macros: list[str]) -> None:
    """The individual adjusted values the manuscripts quote, per family and pooled."""
    named = {
        ("spurious", "fair_derpp_vs_der_pp", "AccParity"): "FairderppAccParity",
        ("spurious", "fair_gem_vs_agem", "AccParity"): "FairgemAccParity",
        ("bios", "fair_derpp_vs_derpp", "EO"): "BiosFairderppEO",
    }
    for i, r in enumerate(perm):
        key = (r["benchmark"], r["subject"], r["metric"])
        if key in named:
            stem = named[key]
            macros.append(
                f"\\newcommand{{\\Perm{stem}Holm}}{{{family_adj[i]:.3f}}}")
            macros.append(
                f"\\newcommand{{\\Perm{stem}HolmPooled}}{{{pooled_adj[i]:.3f}}}")


def _e1c_sig_counts(perm: list[dict], per_family: dict[str, list[int]], family_adj: list[float],
                    macros: list[str]) -> None:
    """Per benchmark, how many of the family clear 0.05 before and after correction. The
    gap between these two counts is the finding."""
    for bench, idxs in sorted(per_family.items()):
        tag = "Spurious" if bench == "spurious" else "Bios"
        raw = sum(1 for i in idxs if float(perm[i]["p_value"]) < 0.05)
        adj = sum(1 for i in idxs if family_adj[i] < 0.05)
        macros.append(f"\\newcommand{{\\PermNSig{tag}}}{{{raw}}}")
        macros.append(f"\\newcommand{{\\PermNSigHolm{tag}}}{{{adj}}}")


# --------------------------------------------------------------------------
# Realized-step rates: how often the projected constraint survives the optimizer
# --------------------------------------------------------------------------
def study_realized(rows: list[dict], macros: list[str]) -> None:
    """Fraction of sampled updates where the applied step keeps the half-space.

    The paper reports this as a range across methods. It was hand-typed, which
    is exactly the kind of value that goes stale when a campaign is rerun.
    """
    path = AUDIT / "mechanism_diagnostics.csv"
    if not path.exists():
        return
    with path.open(newline="") as fh:
        data = [r for r in csv.DictReader(fh)
                if r.get("benchmark") == "spurious" and r.get("realized_safety_rate")]
    if not data:
        return
    per_method = {}
    for r in data:
        per_method.setdefault(r["method"], []).append(float(r["realized_safety_rate"]))
    means = {m: float(np.mean(v)) for m, v in per_method.items()}
    for m, v in means.items():
        tag = "Fairgem" if m == "fair_gem" else "Fairderpp" if m == "fair_derpp" else m
        macros.append(f"\\newcommand{{\\Realized{tag}Pct}}{{{v * 100:.0f}}}")
        rows.append({
            "study": "realized_step", "benchmark": "spurious", "subject": m,
            "metric": "realized_safety_rate (method-level mean)",
            "value": f"{v:.4f}", "p_value": "", "n": len(per_method[m]),
            "note": "fraction of sampled updates whose applied step keeps the half-space",
        })
    macros.append(f"\\newcommand{{\\RealizedLoPct}}{{{min(means.values()) * 100:.0f}}}")
    macros.append(f"\\newcommand{{\\RealizedHiPct}}{{{max(means.values()) * 100:.0f}}}")


# --------------------------------------------------------------------------
# E2 — equal-accuracy comparison against FSW
# --------------------------------------------------------------------------
EQACC_TAGS = (("fsw", "Fsw"), ("fair_gem", "Fairgem"), ("fair_derpp", "Fairderpp"))


def _tradeoff_curves() -> dict[str, list[tuple[float, float, float]]]:
    """Each method's sweep points (BalAcc, AP gap, scale) from tradeoff_curves_agg.csv,
    sorted by BalAcc."""
    curves: dict[str, list[tuple[float, float, float]]] = {}
    with (SPURIOUS_AGG / "tradeoff_curves_agg.csv").open() as fh:
        for row in csv.DictReader(fh):
            curves.setdefault(row["method"], []).append(
                (float(row["bal_mean"]), float(row["acc_parity_mean"]),
                 float(row["scale"])))
    for method in curves:
        curves[method].sort()
    return curves


def _gap_at(pts: list[tuple[float, float, float]], target: float) -> float | None:
    """Linear interpolation of a curve's disparity gap at a target accuracy; None
    outside the curve's accuracy range."""
    xs = [p[0] for p in pts]
    if not (min(xs) <= target <= max(xs)):
        return None
    return float(np.interp(target, xs, [p[1] for p in pts]))


def study_e2(rows: list[dict], macros: list[str]) -> None:
    """E2: the projection methods against FSW at equal accuracy."""
    curves = _tradeoff_curves()
    lo, hi, common = _e2_band(curves, rows, macros)
    for target in np.linspace(lo, hi, 5):
        got = {m: _gap_at(curves[m], float(target)) for m, _ in EQACC_TAGS}
        rows.append({"study": "E2_equal_accuracy", "benchmark": "spurious",
                     "subject": f"balacc={target:.3f}", "metric": "AccParity",
                     "value": "; ".join(f"{m}={v:.4f}" for m, v in got.items() if v is not None),
                     "p_value": "", "n": 5,
                     "note": "" if common else "union-band target; not a comparison"})
    # Headline: the overlap band and each method's gap at its midpoint.
    mid = float((lo + hi) / 2)
    macros.append(f"\\newcommand{{\\EqAccLo}}{{{lo:.3f}}}")
    macros.append(f"\\newcommand{{\\EqAccHi}}{{{hi:.3f}}}")
    macros.append(f"\\newcommand{{\\EqAccMid}}{{{mid:.3f}}}")
    for m, tag in EQACC_TAGS:
        v = _gap_at(curves[m], mid)
        if v is not None:
            macros.append(f"\\newcommand{{\\EqAcc{tag}}}{{{v:.3f}}}")


def _e2_band(curves, rows: list[dict], macros: list[str]) -> tuple[float, float, bool]:
    """The BalAcc band all three methods reach, reported as a row and macros. Returns
    (lo, hi, common): the band, or the union band when the intersection is empty."""
    # Compare only on the accuracy band all three methods actually reach --- and
    # say so when there is none.
    #
    # A silent fallback would mislead: on the tracked sweeps the three methods
    # occupy DISJOINT balanced-accuracy ranges, so the intersection is empty, the
    # fallback widens the band to the union, and every target then lands inside
    # at most one method's curve. The output would look like an equal-accuracy
    # comparison and contain no comparison. So the band status is a row of its
    # own, and a reader of the CSV cannot miss it.
    TRIPLE = ("fsw", "fair_derpp", "fair_gem")
    lows = {m: min(p[0] for p in curves[m]) for m in TRIPLE}
    highs = {m: max(p[0] for p in curves[m]) for m in TRIPLE}
    lo, hi = max(lows.values()), min(highs.values())
    common = lo <= hi
    rows.append({
        "study": "E2_equal_accuracy", "benchmark": "spurious",
        "subject": "common_band", "metric": "BalAcc reachable by all three",
        "value": f"[{lo:.4f},{hi:.4f}]" if common else "EMPTY",
        "p_value": "", "n": 5,
        "note": "; ".join(f"{m} reaches [{lows[m]:.4f},{highs[m]:.4f}]"
                          for m in TRIPLE)
        + ("" if common else
           " -- the intersection is empty, so no accuracy target is reachable "
           "by all three and the targets below use the union band; at most one "
           "method has a value at each"),
    })
    macros.append(f"\\newcommand{{\\EqAccCommonBand}}{{{'yes' if common else 'no'}}}")
    for m, tag in EQACC_TAGS:
        macros.append(f"\\newcommand{{\\EqAccRangeLo{tag}}}{{{lows[m]:.3f}}}")
        macros.append(f"\\newcommand{{\\EqAccRangeHi{tag}}}{{{highs[m]:.3f}}}")
    if not common:
        lo, hi = min(lows.values()), max(highs.values())
    return lo, hi, common


# --------------------------------------------------------------------------
# E3 — the collapsed-head fairness artifact
# --------------------------------------------------------------------------
def study_e3(rows: list[dict], macros: list[str]) -> None:
    """E3: the collapsed-head fairness artifact."""
    with (BIOS_AGG / "results_test_summary.csv").open() as fh:
        data = {r["method"]: r for r in csv.DictReader(fh)}
    collapsed, healthy = [], []
    for method, row in data.items():
        acc, eo = float(row["BalAcc_mean"]), float(row["EO_mean"])
        bucket = "collapsed" if acc < 0.30 else ("healthy" if acc > 0.50 else "intermediate")
        rows.append({
            "study": "E3_collapse_artifact", "benchmark": "bios",
            "subject": method, "metric": "BalAcc_head;EO_head",
            # n is the seed count the mean was taken over, read from the source
            # summary rather than asserted. It was hardcoded to 3 here, which
            # understated the evidence behind the ledger's flagship row: the
            # aggregate this study reads carries n_seeds=10 per method.
            "value": f"{acc:.4f};{eo:.4f}", "p_value": "",
            "n": int(row["n_seeds"]),
            "note": bucket,
        })
        (collapsed if bucket == "collapsed" else
         healthy if bucket == "healthy" else []).append((method, acc, eo))
    # The trap, quantified: the lowest gaps belong to the broken models. The
    # comparison point is the functioning model with the lowest gap -- the most
    # favourable working model, not the most accurate one -- because that is the
    # strongest case the artifact has to beat.
    worst_acc = min(healthy, key=lambda t: t[2])
    macros.append(f"\\newcommand{{\\CollapseNCollapsed}}{{{len(collapsed)}}}")
    # Word form as well. The prose reads "N of nine methods", and a numeral next
    # to a spelled-out nine ("4 of nine") is the kind of thing a copy editor
    # catches and a reader trips over.
    _words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
              7: "seven", 8: "eight", 9: "nine", 10: "ten"}
    macros.append(f"\\newcommand{{\\CollapseNCollapsedW}}"
                  f"{{{_words.get(len(collapsed), str(len(collapsed)))}}}")
    macros.append(
        f"\\newcommand{{\\CollapseMaxEO}}{{{max(e for _, _, e in collapsed):.3f}}}")
    macros.append(
        f"\\newcommand{{\\CollapseMaxAcc}}{{{max(a for _, a, _ in collapsed):.3f}}}")
    macros.append(f"\\newcommand{{\\CollapseLowestGapHealthyEO}}{{{worst_acc[2]:.3f}}}")
    macros.append(
        f"\\newcommand{{\\CollapseLowestGapHealthyAcc}}{{{worst_acc[1]:.3f}}}")


# --------------------------------------------------------------------------
# E4 — accuracy-monitor simulation
# --------------------------------------------------------------------------
def _first_alarm(series, threshold, rising: bool):
    """The first task at which series crosses threshold (above it if rising, below
    -threshold if not), skipping undefined entries; None if it never does."""
    for t, v in enumerate(series):
        if v is None or np.isnan(v):
            continue
        if (v > threshold) if rising else (v < -threshold):
            return t
    return None


def _seed_arrays(agg, method: str):
    """A method's per-seed balanced accuracy and AP gap, each (n_seeds, T, T)."""
    return (np.asarray(agg[f"bal_acc__{method}__per_seed"], dtype=float),
            np.asarray(agg[f"eo__{method}__per_seed"], dtype=float))


def _retention_series(acc, gap, s: int) -> tuple[list[float], list[float]]:
    """Seed s's retention drop and past-task gap after each task t (NaN at t=0):
    drop[t] = mean_{i<t} acc[t, i] - acc[i, i], pgap[t] = mean_{i<t} gap[t, i]."""
    drop, pgap = [], []
    for t in range(acc.shape[1]):
        past = [acc[s, t, i] - acc[s, i, i] for i in range(t)]
        pg = [gap[s, t, i] for i in range(t)]
        drop.append(float(np.nanmean(past)) if past else np.nan)
        pgap.append(float(np.nanmean(pg)) if pg else np.nan)
    return drop, pgap


def _alarm_row(method: str, acc, gap, atol: float, gtol: float) -> dict:
    """One E4 grid row: when each alarm fires at these tolerances, and how often the
    disparity alarm fires first."""
    n_seeds = acc.shape[0]
    a_fire, g_fire, gap_first = [], [], []
    for s in range(n_seeds):
        # retention drop on past tasks, and their disparity
        drop, pgap = _retention_series(acc, gap, s)
        af = _first_alarm(drop, atol, rising=False)
        gf = _first_alarm(pgap, gtol, rising=True)
        a_fire.append(np.nan if af is None else af)
        g_fire.append(np.nan if gf is None else gf)
        gap_first.append(1 if gf is not None and (af is None or gf < af) else 0)
    return {
        "study": "E4_monitor", "benchmark": "spurious",
        "subject": method,
        "metric": f"acc_tol={atol};gap_tol={gtol}",
        "value": f"acc_alarm={np.nanmean(a_fire):.2f};"
                 f"gap_alarm={np.nanmean(g_fire):.2f};"
                 f"gap_first={sum(gap_first)}/{n_seeds}",
        "p_value": "", "n": n_seeds,
        "note": f"acc silent on {int(np.sum(np.isnan(a_fire)))}/{n_seeds}; "
                f"gap silent on {int(np.sum(np.isnan(g_fire)))}/{n_seeds}",
    }


def _e4_headline(macros: list[str], agg, atol: float, gtol: float) -> None:
    """Per method at the headline tolerances: seeds whose utility alarm stays silent,
    seeds whose disparity alarm fires, and the mean task it fires at."""
    for method, tag in (("der_pp", "Derpp"), ("fair_derpp", "Fairderpp"),
                        ("fsw", "Fsw"), ("fair_gem", "Fairgem"),
                        ("agem", "Agem")):
        acc, gap = _seed_arrays(agg, method)
        n_seeds = acc.shape[0]
        a_silent = g_fired = 0
        fire_tasks = []
        for s in range(n_seeds):
            drop, pgap = _retention_series(acc, gap, s)
            a_silent += _first_alarm(drop, atol, rising=False) is None
            gf = _first_alarm(pgap, gtol, rising=True)
            g_fired += gf is not None
            fire_tasks += [] if gf is None else [gf]
        macros.append(f"\\newcommand{{\\Mon{tag}AccSilent}}{{{a_silent}}}")
        macros.append(f"\\newcommand{{\\Mon{tag}GapFired}}{{{g_fired}}}")
        if fire_tasks:
            macros.append(
                f"\\newcommand{{\\Mon{tag}GapTask}}{{{np.mean(fire_tasks):.1f}}}".replace(".0}", "}"))
    macros.append(f"\\newcommand{{\\MonSeeds}}{{{n_seeds}}}")
    macros.append(f"\\newcommand{{\\MonAccTol}}{{{int(atol * 100)}}}")
    macros.append(f"\\newcommand{{\\MonGapTol}}{{{gtol:.2f}}}")
    macros.append(f"\\newcommand{{\\MonAccTolTight}}{{{2}}}")


def _e4_threshold(macros: list[str], agg, atol: float, gtol: float) -> None:
    """How the silent utility monitor depends on the tolerance."""
    # Threshold dependence, stated rather than left to the CSV: the silent
    # utility monitor is a property of the tolerance, so the manuscript reports
    # the middle tolerance too, and the largest retention loss each method ever
    # shows (the tolerance below which its utility alarm would have fired).
    mid = 0.05
    macros.append(f"\\newcommand{{\\MonAccTolMid}}{{{int(mid * 100)}}}")
    for method, tag in (("der_pp", "Derpp"), ("joint_retrain", "Joint"),
                        ("fair_derpp", "Fairderpp")):
        acc, gap = _seed_arrays(agg, method)
        series = [_retention_series(acc, gap, s) for s in range(acc.shape[0])]
        D = np.asarray([drop[1:] for drop, _ in series])
        G = np.asarray([pgap[1:] for _, pgap in series])
        worst_loss = -D.min(axis=1)                     # per seed, >= 0
        macros.append(f"\\newcommand{{\\Mon{tag}MaxDrop}}"
                      f"{{{100 * worst_loss.mean():.1f}}}")
        macros.append(f"\\newcommand{{\\Mon{tag}AccSilentMid}}"
                      f"{{{int((worst_loss <= mid).sum())}}}")
        if tag == "Joint":
            macros.append(f"\\newcommand{{\\MonJointAccSilent}}"
                          f"{{{int((worst_loss <= atol).sum())}}}")
            macros.append(f"\\newcommand{{\\MonJointGapFired}}"
                          f"{{{int((G.max(axis=1) > gtol).sum())}}}")


def _e4_identity(macros: list[str], agg, atol: float) -> None:
    """Why the retention monitor can be blind, with DER++'s third task as the example."""
    # Why the retention monitor can be blind. Spurious Shift is 80/20 by group
    # with labels balanced within groups, so balanced accuracy is (to within
    # 0.001 on average over every cell of every method) 0.8 x majority + 0.2 x
    # minority. A retention tolerance of `atol` therefore admits a minority
    # loss of atol / 0.2 with the majority flat.
    minority_share = 0.2
    acc = np.asarray(agg["bal_acc__der_pp__per_seed"], dtype=float)
    worst = np.asarray(agg["worst_group__der_pp__per_seed"], dtype=float)
    ap = np.asarray(agg["eo__der_pp__per_seed"], dtype=float)
    pred = (1 - minority_share) * (worst + ap) + minority_share * worst
    macros.append(f"\\newcommand{{\\MonMinorityShare}}{{{int(minority_share * 100)}}}")
    macros.append(f"\\newcommand{{\\MonMinorityAdmit}}"
                  f"{{{int(round(100 * atol / minority_share))}}}")
    macros.append(f"\\newcommand{{\\MonIdentityDev}}"
                  f"{{{float(np.nanmean(np.abs(acc - pred))):.3f}}}")
    # Worked example: DER++ on the third task (index 2), the earliest task
    # learned before the shortcut strengthens sharply at the task-3 rotation.
    ex = 2
    T = acc.shape[1]
    macros.append(f"\\newcommand{{\\MonExAccDrop}}"
                  f"{{{100 * np.mean(acc[:, ex, ex] - acc[:, T - 1, ex]):.0f}}}")
    macros.append(f"\\newcommand{{\\MonExWorstDrop}}"
                  f"{{{100 * np.mean(worst[:, ex, ex] - worst[:, T - 1, ex]):.0f}}}")
    macros.append(f"\\newcommand{{\\MonExGapLearned}}{{{np.mean(ap[:, ex, ex]):.2f}}}")
    macros.append(f"\\newcommand{{\\MonExGapFinal}}{{{np.mean(ap[:, T - 1, ex]):.2f}}}")


def study_e4(rows: list[dict], macros: list[str]) -> None:
    """Retention monitors: does a disparity alarm fire before a utility alarm?

    A deployment monitor does not watch average accuracy over a growing task
    set -- that legitimately falls when harder tasks arrive, and on this
    benchmark it drops for every method at the task-3 rotation. What it watches
    is *retention*: performance on what the model was already good at. So the
    utility monitor tracks the mean drop on past tasks relative to when each was
    learned, and alarms when that exceeds `tol`. The fairness monitor tracks the
    mean accuracy-parity gap on those same past tasks and alarms at `gap_tol`.

    Thresholds are conventions, so both are swept and we report the ordering --
    which alarm fires first -- which is the threshold-robust statement.
    """
    agg = np.load(SPURIOUS_AGG / "results_agg.npz", allow_pickle=True)
    for method in (str(m) for m in agg["methods"]):
        acc, gap = _seed_arrays(agg, method)
        rows += [_alarm_row(method, acc, gap, atol, gtol)
                 for atol in (0.02, 0.05, 0.10) for gtol in (0.10, 0.15, 0.20)]

    # Headline at a 10% retention tolerance -- the regime in which a deployment
    # would judge the model to be retaining acceptably, and therefore the regime
    # in which a silent utility monitor is the interesting result. At tighter
    # tolerances the task-3 feature rotation trips both alarms for most methods,
    # which we state rather than tune around.
    atol, gtol = 0.10, 0.15
    _e4_headline(macros, agg, atol, gtol)
    _e4_threshold(macros, agg, atol, gtol)
    _e4_identity(macros, agg, atol)


# --------------------------------------------------------------------------
# E5 — cost per unit of disparity reduction
# --------------------------------------------------------------------------
def study_e5(rows: list[dict], macros: list[str]) -> None:
    """E5: extra wall-clock per point of disparity removed, against the replay backbone."""
    for bench, code, ref in (("spurious", SPURIOUS_AGG, "der_pp"), ("bios", BIOS_AGG, "derpp")):
        with (code / "runtime_summary.csv").open() as fh:
            rt = {r["method"]: r for r in csv.DictReader(fh)}
        summary_name = ("results_summary.csv" if bench == "spurious"
                        else "results_test_summary.csv")
        gap_col = "AccParity_mean"
        with (code / summary_name).open() as fh:
            res = {r["method"]: r for r in csv.DictReader(fh)}
        base_gap = float(res[ref][gap_col])
        base_time = float(rt[ref]["total_seconds_mean"])
        # FSW's wall-clock relative to ordinary replay in the released
        # environment, so the text can state it next to the projection costs.
        tag = "Sp" if bench == "spurious" else "Bi"
        macros.append(f"\\newcommand{{\\Rt{tag}FswOverDerpp}}"
                      f"{{{float(rt['fsw']['total_seconds_mean']) / base_time:.2f}}}")
        for method in (m for m in rt if m in res and m != ref):
            gap = float(res[method][gap_col])
            reduction = base_gap - gap
            extra = float(rt[method]["total_seconds_mean"]) - base_time
            rows.append({
                "study": "E5_cost", "benchmark": bench, "subject": method,
                "metric": "gap_reduction_vs_replay_backbone;extra_seconds;seconds_per_point",
                "value": f"{reduction:.4f};{extra:.1f};"
                         f"{(extra / (reduction * 100)) if reduction > 1e-6 else float('nan'):.1f}",
                "p_value": "", "n": int(rt[method]["n_seeds"]),
                "note": f"relative to {ref}",
            })


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks, so exact ties do not bias the correlation either way."""
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    for v in np.unique(x):
        tie = x == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return ranks


def _spearman_exact(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """Spearman rho with an EXACT two-sided permutation p-value.

    Nine methods means 9! = 362880 rank orderings, so the null is enumerable and
    the asymptotic approximation is unnecessary -- the same reason study_e1
    enumerates sign flips instead of trusting a t-approximation at these sizes.
    Pearson-on-average-ranks rather than the 1-6*sum(d^2) shortcut, which is only
    valid without ties.
    """
    ra, rb = _avg_ranks(a), _avg_ranks(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    ra_c = ra - ra.mean()
    denom = float(np.sqrt((ra_c ** 2).sum() * ((rb - rb.mean()) ** 2).sum()))
    perms = np.array(list(itertools.permutations(rb)), dtype=float)
    null = ((perms - perms.mean(axis=1, keepdims=True)) @ ra_c) / denom
    p = float((np.abs(null) >= abs(rho) - 1e-12).mean())
    return rho, p, len(null)


def study_e6(rows: list[dict], macros: list[str]) -> None:
    """Does the readout disagreement survive freezing the encoder?

    The main text reports that memory-refit and shared-data NCM rank the methods
    differently. That is only worth reporting if something causes it. Freezing
    the encoder removes end-to-end plasticity and changes nothing else, so
    comparing readout concordance across the two arms isolates plasticity as the
    cause instead of leaving the disagreement unexplained.
    """
    arms = (("finetuned", "Ft", BIOS_AGG), ("frozen", "Fz", BIOS_FROZEN_AGG))
    for _, _, code in arms:
        if not ((code / "results_ncm_full_summary.csv").exists()
                and (code / "results_retune_summary.csv").exists()):
            return          # emit nothing rather than half a comparison
    for arm, tag, code in arms:
        with (code / "results_ncm_full_summary.csv").open() as fh:
            ncm = {r["method"]: float(r["BalAcc_mean"]) for r in csv.DictReader(fh)}
        with (code / "results_retune_summary.csv").open() as fh:
            mem = {r["method"]: float(r["BalAcc_mean"]) for r in csv.DictReader(fh)}
        shared = sorted(set(ncm) & set(mem))
        rho, pv, n_null = _spearman_exact(
            np.array([ncm[m] for m in shared]), np.array([mem[m] for m in shared]))
        floor = 1.0 / n_null
        pstr = f"$<${floor:.5f}" if pv < floor else f"{pv:.4f}"
        macros.append(f"\\newcommand{{\\RhoReadout{tag}}}{{{rho:.3f}}}")
        macros.append(f"\\newcommand{{\\RhoReadout{tag}P}}{{{pstr}}}")
        macros.append(f"\\newcommand{{\\RhoReadout{tag}N}}{{{len(shared)}}}")
        rows.append({
            "study": "E6_readout_concordance", "benchmark": "bios",
            "subject": f"{arm}_encoder",
            "metric": "spearman_rho__ncm_vs_memory_refit",
            "value": f"{rho:.4f}", "p_value": f"{pv:.6f}", "n": len(shared),
            "note": f"exact two-sided permutation over {n_null} rank orderings",
        })
    macros.append("")



# --------------------------------------------------------------------------
# E7 — the Spurious control runs: projection 2x2, penalty sweep, drift factors
# --------------------------------------------------------------------------
GROUP1 = SPURIOUS_CONTROLS["projection_penalty_drift"]
PROJ_ARMS = {"derpp_coef_off": "DerppOff", "derpp_coef_on": "DerppOn",
             "fair_derpp_off": "FairOff", "fair_derpp": "FairOn"}
LETTERS = "ABCDEFGHIJKLMNO"  # LaTeX names cannot hold digits


def _cell(mean: float, sd: float) -> str:
    r"""A table cell in numbers.tex's style: .876{\tiny$\pm$.002}."""
    return f"{mean:.3f}".replace("0.", ".", 1) + "{\\tiny$\\pm$" + f"{sd:.3f}".replace("0.", ".", 1) + "}"


def _control_series(table: list[dict], study: str, cell: str, method: str, key: str) -> np.ndarray:
    """Per-seed values [S], in seed order; fails if the arm is missing."""
    sel = sorted((int(r["seed"]), float(r[key])) for r in table
                 if (r["study"], r["cell"], r["method"]) == (study, cell, method))
    assert len(sel) == 10, f"{study}/{cell}/{method}: {len(sel)} seeds, expected 10"
    return np.array([v for _, v in sel])


def study_e7_control_runs(rows: list[dict], macros: list[str]) -> None:
    """Macros for the control runs. The penalty point is the lowest-AP lambda whose
    mean BalAcc is within 0.005 of the projection arm with the same coefficients,
    read off the test-set sweep, so it locates the frontier, not a tuned model."""
    with (GROUP1 / "per_seed.csv").open() as fh:
        runs = list(csv.DictReader(fh))
    with (GROUP1 / "monitor.csv").open() as fh:
        mon = list(csv.DictReader(fh))
    proj = lambda m, k: _control_series(runs, "projection", "2x2", m, k)  # noqa: E731
    for arm, tag in PROJ_ARMS.items():
        for key, name in (("bal_acc", "BalAcc"), ("ap", "AP"), ("retention_drop", "Ret")):
            x = proj(arm, key)
            macros.append(f"\\newcommand{{\\RvProj{tag}{name}}}{{{_cell(x.mean(), x.std(ddof=1))}}}")
    for coef, off, on in (("Derpp", "derpp_coef_off", "derpp_coef_on"), ("Fair", "fair_derpp_off", "fair_derpp")):
        drop = proj(off, "ap") - proj(on, "ap")
        macros.append(f"\\newcommand{{\\RvProjFold{coef}}}{{{proj(off, 'ap').mean() / proj(on, 'ap').mean():.1f}}}")
        macros.append(f"\\newcommand{{\\RvProjAPDrop{coef}}}{{{drop.mean():.3f}}}")
        macros.append(f"\\newcommand{{\\RvProjAPDropSeeds{coef}}}{{{int((drop > 0).sum())}}}")
        rows.append({"study": "E7_projection_2x2", "benchmark": "spurious", "subject": f"{coef}_coefficients",
                     "metric": "AP_drop_from_projection", "value": f"{drop.mean():.4f}", "p_value": "",
                     "n": 10, "note": f"{int((drop > 0).sum())}/10 seeds lower with projection"})
    gains = [proj("fair_derpp_off", "retention_drop") - proj("derpp_coef_off", "retention_drop"),
             proj("fair_derpp", "retention_drop") - proj("derpp_coef_on", "retention_drop")]
    macros.append(f"\\newcommand{{\\RvCoefRetGainLo}}{{{min(g.mean() for g in gains):.3f}}}")
    macros.append(f"\\newcommand{{\\RvCoefRetGainHi}}{{{max(g.mean() for g in gains):.3f}}}")
    cost = np.mean([(proj(off, "bal_acc") - proj(on, "bal_acc")).mean()
                    for off, on in (("derpp_coef_off", "derpp_coef_on"), ("fair_derpp_off", "fair_derpp"))])
    macros.append(f"\\newcommand{{\\RvProjBalCost}}{{{cost:.3f}}}")
    _control_penalty(runs, proj, rows, macros)
    _control_factors(mon, runs, macros)


def _control_penalty(runs: list[dict], proj, rows: list[dict], macros: list[str]) -> None:
    lams = sorted({r["method"] for r in runs if r["study"] == "penalty"}, key=lambda m: float(m.split("_")[1]))
    assert len(lams) == len(LETTERS), f"expected {len(LETTERS)} lambdas, found {len(lams)}"
    pen = lambda m, k: _control_series(runs, "penalty", "lambda_sweep", m, k)  # noqa: E731
    for letter, m in zip(LETTERS, lams):
        macros.append(f"\\newcommand{{\\RvPenLam{letter}}}{{{float(m.split('_')[1]):g}}}")
        for key, name in (("bal_acc", "BalAcc"), ("ap", "AP"), ("retention_drop", "Ret")):
            x = pen(m, key)
            macros.append(f"\\newcommand{{\\RvPen{letter}{name}}}{{{_cell(x.mean(), x.std(ddof=1))}}}")
    floor = proj("derpp_coef_on", "bal_acc").mean() - 0.005
    pick = min((m for m in lams if pen(m, "bal_acc").mean() >= floor), key=lambda m: pen(m, "ap").mean())
    diff = pen(pick, "ap") - proj("derpp_coef_on", "ap")
    for key, name in (("bal_acc", "BalAcc"), ("ap", "AP"), ("retention_drop", "Ret")):
        macros.append(f"\\newcommand{{\\RvPenSel{name}}}{{{pen(pick, key).mean():.3f}}}")
        macros.append(f"\\newcommand{{\\RvProjDerppOn{name}n}}{{{proj('derpp_coef_on', key).mean():.3f}}}")
    macros.append(f"\\newcommand{{\\RvPenSelLam}}{{{float(pick.split('_')[1]):.2f}}}")
    macros.append(f"\\newcommand{{\\RvPenSelAPWins}}{{{int((diff < 0).sum())}}}")
    rows.append({"study": "E7_penalty_frontier", "benchmark": "spurious", "subject": pick,
                 "metric": "AP_minus_projection_same_coefficients", "value": f"{diff.mean():.4f}",
                 "p_value": "", "n": 10, "note": f"lower on {int((diff < 0).sum())}/10 seeds; test-set frontier"})


def _control_factors(mon: list[dict], runs: list[dict], macros: list[str]) -> None:
    cells = sorted({r["cell"] for r in mon if r["study"] == "factors"}, reverse=True)
    grow = {}
    for c in cells:
        tag = "".join(("" if c.split("_")[i][-1] == "1" else "No") + w for i, w in enumerate(("Rot", "Dec", "Esc")))
        for m, mt in (("der_pp", "Derpp"), ("joint_retrain", "Joint"), ("fair_derpp", "Fair")):
            sel = [r for r in mon if (r["study"], r["cell"], r["method"]) == ("factors", c, m)]
            dis = sum(1 for r in sel if r["acc_alarm"] == "0" and r["gap_alarm"] == "1")
            g = np.array([float(r["gap_growth"]) for r in sel])
            grow[(c, m)] = g.mean()
            macros.append(f"\\newcommand{{\\RvFac{tag}{mt}Dis}}{{{dis}}}")
            macros.append(f"\\newcommand{{\\RvFac{tag}{mt}Grow}}{{{_cell(g.mean(), g.std(ddof=1))}}}")
            # The gap level the alarm compares with gamma, beside its growth: a cell can
            # disagree on level alone (audit F1).
            past = _control_series(runs, "factors", c, m, "past_ap")
            macros.append(f"\\newcommand{{\\RvFac{tag}{mt}Past}}{{{_cell(past.mean(), past.std(ddof=1))}}}")
    rot = [v for (c, m), v in grow.items() if c.startswith("rot1") and m != "fair_derpp"]
    norot = [v for (c, m), v in grow.items() if c.startswith("rot0") and m != "fair_derpp"]
    for name, vals in (("Rot", rot), ("NoRot", norot)):
        macros.append(f"\\newcommand{{\\RvFacGrow{name}Lo}}{{{min(vals):.3f}}}")
        macros.append(f"\\newcommand{{\\RvFacGrow{name}Hi}}{{{max(vals):.3f}}}")
    stat = _control_series(runs, "factors", "rot0_dec0_esc0", "der_pp", "ap")
    macros.append(f"\\newcommand{{\\RvFacStationaryAP}}{{{stat.mean():.3f}}}")


# --------------------------------------------------------------------------
# E8 — the second group of Spurious control runs: tuned penalty, post-Adam
# projection, re-tuned selection weight. Descriptive, read by the rules fixed in
# commit e1aa969 before the runs were aggregated; no hypothesis tests.
# --------------------------------------------------------------------------
GROUP2 = SPURIOUS_CONTROLS["tuned_penalty_post_adam"]
RELEASED_TEST = SPURIOUS_AGG / "results_test_agg.npz"
METRIC_TAGS = (("bal_acc", "BalAcc"), ("ap", "AP"), ("retention_drop", "Ret"))
METHOD_TAGS = {"joint_retrain": "Joint", "finetune": "Finetune", "agem": "Agem", "der_pp": "Derpp",
               "group_dro": "Dro", "fairl": "Fairl", "fsw": "Fsw", "fair_gem": "FairGem",
               "fair_derpp": "FairDerpp"}
WEIGHT_TAGS = {"w0.25": "Low", "w1.5": "High"}  # AP weight in the tuning objective; released: 0.75


def _arm_cells(series, prefix: str, macros: list[str]) -> None:
    """BalAcc, AP and retention cells for one arm; series(key) -> per-seed values [S]."""
    for key, name in METRIC_TAGS:
        x = series(key)
        macros.append(f"\\newcommand{{\\{prefix}{name}}}{{{_cell(x.mean(), x.std(ddof=1))}}}")


def _paired(diff: np.ndarray, prefix: str, macros: list[str]) -> None:
    """Mean of a per-seed difference [S] and how many seeds go each way."""
    macros.append(f"\\newcommand{{\\{prefix}Diff}}{{{diff.mean():.3f}}}")
    macros.append(f"\\newcommand{{\\{prefix}Lower}}{{{int((diff < 0).sum())}}}")
    macros.append(f"\\newcommand{{\\{prefix}Higher}}{{{int((diff > 0).sum())}}}")


def _kendall_tau(a: list[float], b: list[float]) -> float:
    """Kendall's tau between two scorings of the same items; fails on a tie, where tau-a and
    tau-b part ways."""
    pairs = [(a[i] - a[j]) * (b[i] - b[j]) for i in range(len(a)) for j in range(i + 1, len(a))]
    assert all(p != 0 for p in pairs), "tied seed means: tau-a and tau-b differ"
    return sum(1 if p > 0 else -1 for p in pairs) / len(pairs)


def study_e8_control_runs2(rows: list[dict], macros: list[str]) -> None:
    """Macros for the second control group (results/controls/spurious_tuned_penalty_post_adam/)."""
    with (GROUP2 / "per_seed.csv").open() as fh:
        runs = list(csv.DictReader(fh))
    with (GROUP1 / "per_seed.csv").open() as fh:
        phase1 = list(csv.DictReader(fh))
    manifest = json.loads((GROUP2 / "manifest.json").read_text())
    _e8_penalty_tuned(runs, phase1, manifest, rows, macros)
    _e8_post_adam(runs, rows, macros)
    _e8_weight_retune(runs, manifest, rows, macros)


def _e8_penalty_tuned(runs, phase1, manifest, rows, macros) -> None:
    """The tuned penalty, read against phase 1's DER++-coefficient projection arm."""
    arm = lambda m: lambda k: _control_series(runs, "penalty_tuned", "tuned", m, k)  # noqa: E731
    ref = lambda k: _control_series(phase1, "projection", "2x2", "derpp_coef_on", k)  # noqa: E731
    for method, tag in (("penalty_tuned", "Pen"), ("der_pp", "Derpp"), ("fair_derpp", "FairDerpp")):
        _arm_cells(arm(method), f"RvTuned{tag}", macros)
    lam = manifest["cells"]["penalty_tuned/tuned"]["tuned"]["DERPP_FAIR_LAMBDA"]
    macros.append(f"\\newcommand{{\\RvTunedLam}}{{{lam:.2f}}}")
    for key, name in METRIC_TAGS:
        _paired(arm("penalty_tuned")(key) - ref(key), f"RvTunedVsProj{name}", macros)
    diff = arm("penalty_tuned")("ap") - ref("ap")
    rows.append({"study": "E8_penalty_tuned", "benchmark": "spurious", "subject": f"lambda={lam:.4f}",
                 "metric": "AP_minus_projection_same_coefficients", "value": f"{diff.mean():.4f}",
                 "p_value": "", "n": 10, "note": f"lower on {int((diff < 0).sum())}/10 seeds; "
                                                 "15 trials over 1 parameter vs 15 over 4"})


def _e8_post_adam(runs, rows, macros) -> None:
    """The projection applied to AdamW's realized step, beside the released arms (diagnostic)."""
    arm = lambda m: lambda k: _control_series(runs, "post_adam", "main", m, k)  # noqa: E731
    for base, tag in (("fair_gem", "FairGem"), ("fair_derpp", "FairDerpp")):
        for method, t in ((base, tag), (f"{base}_post", f"{tag}Post")):
            _arm_cells(arm(method), f"RvPost{t}", macros)
            rate = arm(method)("realized_safety_rate")
            macros.append(f"\\newcommand{{\\RvPost{t}Realized}}{{{_cell(rate.mean(), rate.std(ddof=1))}}}")
        for key, name in METRIC_TAGS:
            _paired(arm(f"{base}_post")(key) - arm(base)(key), f"RvPost{tag}Vs{name}", macros)
        rate = arm(f"{base}_post")("realized_safety_rate")
        rows.append({"study": "E8_post_adam", "benchmark": "spurious", "subject": f"{base}_post",
                     "metric": "realized_safety_rate", "value": f"{rate.mean():.4f}", "p_value": "",
                     "n": 10, "note": "diagnostic; margins tuned for the pre-Adam variant"})


def _released_test_ap() -> dict[str, float]:
    """Seed-mean final-row test AP per method at the released selection weight 0.75."""
    with np.load(RELEASED_TEST, allow_pickle=True) as d:
        assert list(d["seeds"]) == list(range(10)), "released aggregate is not seeds 0-9"
        return {m: float(np.nanmean(d[f"eo__{m}__per_seed"][:, -1], axis=1).mean()) for m in METHOD_TAGS}


def _e8_weight_retune(runs, manifest, rows, macros) -> None:
    """Per AP weight: the selected settings, the projection's sign against its backbone, and
    the ranking's stability."""
    released = _released_test_ap()
    for cell, wt in WEIGHT_TAGS.items():
        for key, value in manifest["cells"][f"weight_retune/{cell}"]["tuned"].items():
            name = "".join(part.capitalize() for part in key.split("_"))  # DERPP_ALPHA -> DerppAlpha
            macros.append(f"\\newcommand{{\\RvW{wt}{name}}}{{{value:.4f}}}" if isinstance(value, float)
                          else f"\\newcommand{{\\RvW{wt}{name}}}{{{value}}}")
        ap = lambda m: _control_series(runs, "weight_retune", cell, m, "ap")  # noqa: E731
        for m, tag in METHOD_TAGS.items():
            macros.append(f"\\newcommand{{\\RvW{wt}{tag}AP}}{{{_cell(ap(m).mean(), ap(m).std(ddof=1))}}}")
        _paired(ap("fair_gem") - ap("agem"), f"RvW{wt}Gem", macros)
        _paired(ap("fair_derpp") - ap("der_pp"), f"RvW{wt}Der", macros)
        tau = _kendall_tau([ap(m).mean() for m in METHOD_TAGS], [released[m] for m in METHOD_TAGS])
        macros.append(f"\\newcommand{{\\RvW{wt}Tau}}{{{tau:.2f}}}")
        rows.append({"study": "E8_weight_retune", "benchmark": "spurious", "subject": cell,
                     "metric": "kendall_tau_vs_0.75", "value": f"{tau:.4f}", "p_value": "", "n": 9,
                     "note": "nine methods' seed-mean test AP"})


# --------------------------------------------------------------------------
# E9 — measurements the appendix quotes, read from the tracked files that hold them
# --------------------------------------------------------------------------
def _csv_rows(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def study_e9_appendix(rows: list[dict], macros: list[str]) -> None:
    """Worst-group switch rates, FSW sample retention, and the conditional-surrogate pilot."""
    diag = _csv_rows(AUDIT / "mechanism_diagnostics.csv")
    for bench, tag in (("spurious", "Spurious"), ("bios", "Bios")):
        rates = [np.mean([float(r["worst_group_switch_rate"]) for r in diag
                          if (r["benchmark"], r["method"]) == (bench, m)]) for m in ("fair_gem", "fair_derpp")]
        macros.append(f"\\newcommand{{\\DiagSwitch{tag}Lo}}{{{100 * min(rates):.0f}}}")
        macros.append(f"\\newcommand{{\\DiagSwitch{tag}Hi}}{{{100 * max(rates):.0f}}}")
    kept = [float(r["kept_frac_mean"]) for r in _csv_rows(SPURIOUS_DIAG / "fsw_runtime_audit.csv")
            if r["row_type"] == "weight_task"]
    assert len(kept) == 25, f"expected 5 seeds x 5 weighted tasks of FSW retention, found {len(kept)}"
    for name, v in (("Mean", np.mean(kept)), ("Min", min(kept)), ("Max", max(kept))):
        macros.append(f"\\newcommand{{\\FswKept{name}}}{{{100 * v:.1f}}}")
    pilot = _csv_rows(BIOS_DIAG / "pilot_conditional.csv")
    assert len(pilot) == 1, "pilot_conditional.csv should hold the one conditional study"
    probe = {r["mode"]: r for r in _csv_rows(BIOS_DIAG / "pilot_eo_probe.csv")}
    macros.append(f"\\newcommand{{\\CondPilotComposite}}{{{float(pilot[0]['best_val_score']):.3f}}}")
    macros.append(f"\\newcommand{{\\CondPilotCompositeRef}}{{{float(pilot[0]['reference_unconditional_score']):.3f}}}")
    for key, name in (("eo", "EO"), ("acc_parity", "AP")):
        macros.append(f"\\newcommand{{\\CondPilot{name}}}{{{float(probe['conditional'][key]):.3f}}}")
        macros.append(f"\\newcommand{{\\CondPilot{name}Ref}}{{{float(probe['unconditional'][key]):.3f}}}")


# --------------------------------------------------------------------------
# E10 — the third group of Spurious control runs: the penalty with DER++'s replay
# weights tuned too, and the post-Adam arms tuned for themselves. Each new arm is
# paired by seed with its references in the second control group, read by the
# rules commits 563e632 and 77c38e4 fixed before the runs; no hypothesis tests.
# --------------------------------------------------------------------------
GROUP3 = SPURIOUS_CONTROLS["joint_penalty_retuned_post_adam"]
JOINT_KEYS = {"PENALTY_JOINT_ALPHA": "Alpha", "PENALTY_JOINT_BETA": "Beta", "PENALTY_JOINT_LAMBDA": "Lam"}
JOINT_REFS = {"der_pp": ("Derpp", 2), "fair_derpp": ("FairDerpp", 4)}  # tag, tuned dimensions
POST_KEYS = {"fair_gem": ("FairGem", {"FAIRGEM_POST_ALPHA": "Alpha", "FAIRGEM_POST_BETA": "Beta"}),
             "fair_derpp": ("FairDerpp", {"FAIRDERPP_POST_ALPHA": "Alpha", "FAIRDERPP_POST_BETA": "Beta",
                                          "FAIRDERPP_POST_EPS_ALPHA": "EpsAlpha",
                                          "FAIRDERPP_POST_EPS_BETA": "EpsBeta"})}


def _tuned_values(tuned: dict, keys: dict, prefix: str, macros: list[str]) -> None:
    """One macro per tuned config key. Every search space starts at 1e-3 or above, so
    three significant figures never print an exponent."""
    for key, name in keys.items():
        macros.append(f"\\newcommand{{\\{prefix}{name}}}{{{tuned[key]:.3g}}}")


def study_e10_control_runs3(rows: list[dict], macros: list[str]) -> None:
    """Macros for the third control group (results/controls/spurious_joint_penalty_retuned_post_adam/)."""
    runs, phase2 = _csv_rows(GROUP3 / "per_seed.csv"), _csv_rows(GROUP2 / "per_seed.csv")
    cells = json.loads((GROUP3 / "manifest.json").read_text())["cells"]
    _e10_penalty_joint(runs, phase2, cells["penalty_joint/tuned"]["tuned"], rows, macros)
    _e10_post_adam_tuned(runs, phase2, cells["post_adam_tuned/tuned"]["tuned"], rows, macros)


def _e10_penalty_joint(runs, phase2, tuned, rows, macros) -> None:
    """The jointly tuned penalty, against DER++ and Fair-DER++ from the penalty_tuned cell."""
    assert set(tuned) == set(JOINT_KEYS), f"penalty_joint tuned {sorted(tuned)}, expected {sorted(JOINT_KEYS)}"
    joint = lambda k: _control_series(runs, "penalty_joint", "tuned", "penalty_joint", k)  # noqa: E731
    _arm_cells(joint, "RvJointPen", macros)
    _tuned_values(tuned, JOINT_KEYS, "RvJoint", macros)
    for ref, (tag, dims) in JOINT_REFS.items():
        for key, name in METRIC_TAGS:
            diff = joint(key) - _control_series(phase2, "penalty_tuned", "tuned", ref, key)
            _paired(diff, f"RvJointVs{tag}{name}", macros)
        diff = joint("ap") - _control_series(phase2, "penalty_tuned", "tuned", ref, "ap")
        rows.append({"study": "E10_penalty_joint", "benchmark": "spurious", "subject": f"penalty_joint_vs_{ref}",
                     "metric": "AP_difference", "value": f"{diff.mean():.4f}", "p_value": "", "n": 10,
                     "note": f"lower on {int((diff < 0).sum())}/10 seeds; 15 trials over 3 parameters "
                             f"vs 15 over {dims}"})


def _e10_post_adam_tuned(runs, phase2, tuned, rows, macros) -> None:
    """The re-tuned post-Adam arms, against the released and the untuned post-Adam arms (diagnostic)."""
    expected = {k for _tag, keys in POST_KEYS.values() for k in keys}
    assert set(tuned) == expected, f"post_adam_tuned tuned {sorted(tuned)}, expected {sorted(expected)}"
    for base, (tag, keys) in POST_KEYS.items():
        arm = lambda k, m=f"{base}_post": _control_series(runs, "post_adam_tuned", "tuned", m, k)  # noqa: E731
        _arm_cells(arm, f"RvPostTuned{tag}", macros)
        rate = arm("realized_safety_rate")
        assert np.isfinite(rate).all(), f"{base}_post: realized safety rate missing; was CLFAIR_STEP_DIAG on?"
        macros.append(f"\\newcommand{{\\RvPostTuned{tag}Realized}}{{{_cell(rate.mean(), rate.std(ddof=1))}}}")
        _tuned_values(tuned, keys, f"RvPostTuned{tag}", macros)
        for (ref, rtag), (key, name) in itertools.product(((base, "Rel"), (f"{base}_post", "Untuned")), METRIC_TAGS):
            diff = arm(key) - _control_series(phase2, "post_adam", "main", ref, key)
            _paired(diff, f"RvPostTuned{tag}Vs{rtag}{name}", macros)
        rows.append({"study": "E10_post_adam_tuned", "benchmark": "spurious", "subject": f"{base}_post_tuned",
                     "metric": "realized_safety_rate", "value": f"{rate.mean():.4f}", "p_value": "", "n": 10,
                     "note": "diagnostic; 15 trials each, the released arms' budget"})


def build() -> tuple[str, str]:
    """(studies.csv, paper/studies.tex) text from every study, in order."""
    rows: list[dict] = []
    macros: list[str] = [
        "% paper/studies.tex",
        "% GENERATED by evaluation/venue_studies.py -- do not edit by hand.",
        "",
    ]
    study_e1(rows, macros)
    study_e1_bios(rows, macros)
    # Must run after both permutation studies: it corrects across their union.
    study_e1_multiplicity(rows, macros)
    study_realized(rows, macros)
    study_e2(rows, macros)
    study_e3(rows, macros)
    study_e4(rows, macros)
    study_e5(rows, macros)
    study_e6(rows, macros)
    study_e7_control_runs(rows, macros)
    study_e8_control_runs2(rows, macros)
    study_e9_appendix(rows, macros)
    study_e10_control_runs3(rows, macros)

    fields = ["study", "benchmark", "subject", "metric", "value", "p_value",
              "p_holm_family", "p_holm_pooled", "n", "note"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue(), "\n".join(macros) + "\n"


def _stale(path: Path, text: str) -> bool:
    """True (after printing the first 20 diff lines) when path does not hold text."""
    if path.exists() and path.read_text() == text:
        return False
    print(f"STALE {path.relative_to(ROOT)}")
    if path.exists():
        print("\n".join(list(difflib.unified_diff(
            path.read_text().splitlines(), text.splitlines(), lineterm="", n=0))[:20]))
    return True


def main() -> int:
    """Write studies.csv and studies.tex, or with --check diff fresh builds against them."""
    csv_text, tex_text = build()
    if "--check" in sys.argv:
        bad = [_stale(path, text) for path, text in ((OUT_CSV, csv_text), (OUT_TEX, tex_text))]
        if not any(bad):
            print("venue studies are current.")
        return 1 if any(bad) else 0
    # LF on every platform: the PDF manifest fingerprints studies.tex, and a
    # CRLF working copy on Windows would not match a fresh clone.
    OUT_CSV.write_text(csv_text, newline="\n")
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text(tex_text, newline="\n")
    n = sum(1 for line in tex_text.splitlines() if line.startswith("\\newcommand"))
    print(f"Wrote {OUT_CSV.name} ({csv_text.count(chr(10)) - 1} rows) "
          f"and {OUT_TEX.relative_to(ROOT)} ({n} macros).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
