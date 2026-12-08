"""emit_numbers.py — generate paper/numbers.tex from the frozen result CSVs.

Every value the manuscripts report is a macro defined here, so no version ever
contains a literal number. One artifact change propagates to every venue, and a
stale value becomes a build failure instead of something a reader has to catch.

Two forms per quantity:
    \\SpDerppAP        .316{\\tiny$\\pm$.006}   table cell, mean +/- sd
    \\SpDerppAPn       0.316                   bare mean, for prose

Usage:
    python evaluation/emit_numbers.py            # write paper/numbers.tex
    python evaluation/emit_numbers.py --check    # regenerate and diff; non-zero on drift
"""

from __future__ import annotations

import csv
import difflib
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.aggregation import sample_std
from clea.paths import (AUDIT, BIOS_AGG, BIOS_DIAG, BIOS_FROZEN_AGG, CONTROLS, PAPER, ROOT, VENUES,
                        SPURIOUS_AGG, SPURIOUS_DIAG)

OUT = PAPER / "numbers.tex"

# method key -> macro fragment. Both trees use these keys, except DER++ which is
# spelled der_pp on Spurious and derpp on BIOS.
METHODS = {
    "joint_retrain": "Joint",
    "finetune": "Finetune",
    "agem": "Agem",
    "der_pp": "Derpp",
    "derpp": "Derpp",
    "group_dro": "Groupdro",
    "fairl": "Fairl",
    "fsw": "Fsw",
    "fair_gem": "Fairgem",
    "fair_derpp": "Fairderpp",
}


def _read(path: Path, key: str = "method") -> dict[str, dict[str, str]]:
    with path.open() as fh:
        return {row[key]: row for row in csv.DictReader(fh)}


def _round(value: float, places: int) -> str:
    """Half-up rounding, matching how the manuscript's tables were typed.

    Binary floats make the naive f-string round 0.0055 down to .005 where the
    paper prints .006. Rounding through Decimal on the *string* form of the CSV
    value reproduces what a person reading the CSV would write.
    """
    quantum = Decimal(1).scaleb(-places)
    return str(Decimal(repr(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def _fmt_cell(mean: float, std: float) -> str:
    """Table form: leading zero stripped, explicit minus, sd in \\tiny."""
    sign = "$-$" if mean < 0 else ""
    m = _round(abs(mean), 3).lstrip("0")
    s = _round(abs(std), 3).lstrip("0")
    return f"{sign}{m}{{\\tiny$\\pm${s}}}"


def _fmt_bare(mean: float, places: int = 3) -> str:
    return _round(mean, places)


def _fmt_p(value: float, places: int = 3) -> str:
    """A p-value, never rounded away to an exact zero.

    At three places a p of 1.07e-4 printed as "0.000", asserting an impossible
    exact zero and a value below the permutation floor the paper states for
    itself. Small p-values instead get as many places as they need to show a
    digit, to a limit: the exact test's floor at 17 seeds is 2/2^17, so six
    places is always enough for a p this machinery can produce.

    A number rather than a "<0.001" bound, so that both prose forms in use --
    "$p=\\Xp$" and "Holm $\\Xholm$" -- stay grammatical without a relation
    baked into the macro. And no braces: check_significance_claims.py matches
    macro bodies with [^{}]* and would stop seeing any macro carrying them,
    silently dropping it from the gate.
    """
    for extra in range(0, 4):
        out = _round(value, places + extra)
        if float(out) != 0.0 or value == 0.0:
            return out
    return out


def _emit(lines: list[str], name: str, mean: float, std: float | None) -> None:
    """Three forms: table cell, bare mean, bare sd.

    The cell form carries \\tiny sizing for the sd, which is right in a table and
    wrong mid-sentence, so prose uses "$\\Xn\\pm\\Xsd$" instead of the cell macro.
    """
    if std is not None:
        lines.append(f"\\newcommand{{\\{name}}}{{{_fmt_cell(mean, std)}}}")
        lines.append(f"\\newcommand{{\\{name}sd}}{{{_fmt_bare(abs(std))}}}")
    lines.append(f"\\newcommand{{\\{name}n}}{{{_fmt_bare(mean)}}}")


def _emit_present(lines, prefix, row, cols):
    """_emit prefix+suffix from row's <col>_mean and <col>_std for each (suffix, col) of
    cols that row carries."""
    for suffix, col in cols:
        if f"{col}_mean" in row:
            _emit(lines, f"{prefix}{suffix}", float(row[f"{col}_mean"]), float(row[f"{col}_std"]))


def _spurious_main_table(lines):
    """Spurious Shift's main table, one macro set per method and metric."""
    lines.append("% --- Spurious Shift, five seeds (results_summary.csv) ---")
    spur = _read(SPURIOUS_AGG / "results_summary.csv")
    spur_metrics = {
        "BalAcc": "BalAcc",
        "AccBWT": "Acc-BWT",
        "AP": "AccParity",
        "EO": "EO",
        "FBWT": "F-BWT",
        "Worst": "WorstGroup",
    }
    for meth, row in spur.items():
        tag = METHODS[meth]
        for suffix, col in spur_metrics.items():
            _emit(lines, f"Sp{tag}{suffix}",
                  float(row[f"{col}_mean"]), float(row[f"{col}_std"]))
    lines.append("")
    return spur


def _bios_main_heads(lines):
    """Bias in Bios's deployed head, memory refit and NCM columns."""
    # Seed count is data, not a constant: this campaign moved BIOS from three
    # seeds to ten and a hardcoded comment would quietly go stale.
    _bios_n = next(iter(_read(BIOS_AGG / "results_summary.csv").values()))["n_seeds"]
    lines.append(f"% --- Bias in Bios, {_bios_n} seeds ---")
    head = _read(BIOS_AGG / "results_test_summary.csv")      # deployed head
    mem = _read(BIOS_AGG / "results_retune_summary.csv")     # memory-refit head
    ncm = _read(BIOS_AGG / "results_ncm_full_summary.csv")   # shared-data NCM
    main = _read(BIOS_AGG / "results_summary.csv")           # carries Acc-BWT

    for meth in head:
        tag = METHODS[meth]
        _emit(lines, f"Bi{tag}HeadBalAcc",
              float(head[meth]["BalAcc_mean"]), float(head[meth]["BalAcc_std"]))
        _emit(lines, f"Bi{tag}HeadEO",
              float(head[meth]["EO_mean"]), float(head[meth]["EO_std"]))
        # Deployed-head accuracy parity. The collapse inversion is reported on EO,
        # and it could depend on our multiclass EO
        # instantiation; AP is a structurally unrelated construction (max-min of
        # per-group macro-recall, not an RMS of one-vs-rest rate gaps), so it is
        # the independent check. TPR gap is not -- it coincides with EO here
        # because the TPR term dominates the max.
        _emit(lines, f"Bi{tag}HeadAP",
              float(head[meth]["AccParity_mean"]),
              float(head[meth]["AccParity_std"]))
        _emit(lines, f"Bi{tag}MemBalAcc",
              float(mem[meth]["BalAcc_mean"]), float(mem[meth]["BalAcc_std"]))
        _emit(lines, f"Bi{tag}MemWorst",
              float(mem[meth]["WorstGroup_mean"]), float(mem[meth]["WorstGroup_std"]))
        _emit(lines, f"Bi{tag}MemTPR",
              float(mem[meth]["TPRGap_mean"]), float(mem[meth]["TPRGap_std"]))
        _emit(lines, f"Bi{tag}MemAP",
              float(mem[meth]["AccParity_mean"]), float(mem[meth]["AccParity_std"]))
        _emit(lines, f"Bi{tag}NCM",
              float(ncm[meth]["BalAcc_mean"]), float(ncm[meth]["BalAcc_std"]))
        _emit(lines, f"Bi{tag}AccBWT",
              float(main[meth]["Acc-BWT_mean"]), float(main[meth]["Acc-BWT_std"]))
    lines.append("")
    return head, mem, _bios_n


def _truncation_budget(lines):
    """What the 32-token input truncation cuts (evaluation/measure_truncation.py)."""
    # The pipeline tokenizes at max_length=32 with truncation, matching the FaIRL
    # reference loader. The manuscripts stated the budget but not its effect;
    # evaluation/measure_truncation.py
    # measures it on the real dataset (CPU only, no training run).
    trunc_path = BIOS_DIAG / "truncation_summary.csv"
    if not trunc_path.exists():
        return
    lines.append("% --- Bias in Bios input truncation (truncation_summary.csv) ---")
    with trunc_path.open() as fh:
        trows = list(csv.DictReader(fh))
    for r in trows:
        tag = {"32": "ThreeTwo", "64": "SixFour", "128": "OneTwoEight"}.get(
            r["max_length"])
        if tag is None:
            continue
        lines.append(f"\\newcommand{{\\TruncPct{tag}}}"
                     f"{{{r['pct_bios_truncated']}}}")
        lines.append(f"\\newcommand{{\\TruncKept{tag}}}"
                     f"{{{r['pct_wordpieces_kept']}}}")
    if trows:
        r0 = trows[0]
        lines.append(f"\\newcommand{{\\TruncMeanTokens}}"
                     f"{{{r0['mean_tokens_untruncated']}}}")
        lines.append(f"\\newcommand{{\\TruncMedianTokens}}"
                     f"{{{r0['median_tokens_untruncated']}}}")
        lines.append(f"\\newcommand{{\\TruncNSampled}}"
                     f"{{{int(r0['n_sampled']):,}}}".replace(",", "{,}"))
    lines.append("")


def _token_budget_probe(lines):
    """What the token budget costs a frozen encoder (evaluation/probe_token_budget.py)."""
    # How much profession / gender information the 32-token budget costs a
    # frozen encoder. Bounds the input-information question without a campaign
    # re-run; says nothing about collapse dynamics, which the appendix states.
    probe_path = BIOS_DIAG / "token_budget_probe.csv"
    if not probe_path.exists():
        return
    lines.append("% --- Frozen-encoder probe by token budget ---")
    with probe_path.open() as fh:
        prows = {int(r["max_length"]): r for r in csv.DictReader(fh)}
    names = {32: "ThreeTwo", 64: "SixFour", 128: "OneTwoEight"}
    for L, tag in names.items():
        if L not in prows:
            continue
        lines.append(f"\\newcommand{{\\ProbeBal{tag}}}"
                     f"{{{prows[L]['profession_balacc']}}}")
        lines.append(f"\\newcommand{{\\ProbeGenderAuc{tag}}}"
                     f"{{{prows[L]['gender_auc']}}}")
    if 32 in prows and 128 in prows:
        gain = (float(prows[128]["profession_balacc"])
                - float(prows[32]["profession_balacc"]))
        mid = (float(prows[64]["profession_balacc"])
               - float(prows[32]["profession_balacc"])) if 64 in prows else None
        lines.append(f"\\newcommand{{\\ProbeGainThreeTwoToOneTwoEight}}"
                     f"{{{gain:.3f}}}")
        if mid is not None:
            lines.append(f"\\newcommand{{\\ProbeGainThreeTwoToSixFour}}"
                         f"{{{mid:.3f}}}")
        lines.append(f"\\newcommand{{\\ProbeGenderAucMin}}"
                     f"{{{min(float(r['gender_auc']) for r in prows.values()):.4f}}}")
    lines.append("")


def _utility_gate(lines, head):
    """The BalAcc floors that select the same eligible set as 0.5."""
    # Deployed-head fairness is only reported above a BalAcc floor of 0.5, and
    # that number looks arbitrary. It is not load-bearing: there is a wide
    # margin between the highest excluded method and the lowest admitted one,
    # so every floor strictly inside that margin picks the same eligible set.
    # Emitting the interval lets the paper say so.
    #
    # The bounds are rounded *inward* (up for the low end, down for the high
    # end), not to nearest. Rounding to nearest produced a printed interval
    # whose endpoints were both wrong: the true margin here is (0.3807, 0.6498),
    # and `[0.38, 0.65]` admits FaIRL at its low end and excludes FSW at its
    # high end -- so the paper's own robustness check on its own remedy stated a
    # false interval. Inward rounding keeps the printed closed interval valid at
    # two decimals whatever the underlying numbers are.
    _gate_cl = {m: float(r["BalAcc_mean"]) for m, r in head.items()
                if m != "joint_retrain"}
    _gate_excl = [v for v in _gate_cl.values() if v <= 0.5]
    _gate_incl = [v for v in _gate_cl.values() if v > 0.5]
    if _gate_excl and _gate_incl:
        _gate_lo = math.ceil(max(_gate_excl) * 100.0) / 100.0
        _gate_hi = math.floor(min(_gate_incl) * 100.0) / 100.0
        lines.append("% --- Utility-gate robustness interval ---")
        lines.append("% Bounds rounded inward, so the printed closed interval is valid.")
        lines.append(f"\\newcommand{{\\GateLo}}{{{_gate_lo:.2f}}}")
        lines.append(f"\\newcommand{{\\GateHi}}{{{_gate_hi:.2f}}}")
        lines.append(f"\\newcommand{{\\GateNEligible}}{{{len(_gate_incl)}}}")
        # The gate could as reasonably be cut on worst-group accuracy as on
        # overall balanced accuracy, since
        # gating a fairness table on an aggregate is itself an aggregate
        # assumption. Emit the count so the answer is generated rather than
        # asserted: if the two gates ever disagree, the sentence has to change.
        _wg = {m: float(r["WorstGroup_mean"]) for m, r in head.items()
               if m != "joint_retrain" and "WorstGroup_mean" in r}
        if _wg:
            _wg_incl = [m for m, v in _wg.items() if v > 0.5]
            lines.append(f"\\newcommand{{\\GateNEligibleWorst}}{{{len(_wg_incl)}}}")
            lines.append(f"\\newcommand{{\\GateWorstAgrees}}"
                         f"{{{'yes' if set(_wg_incl) == {m for m, v in _gate_cl.items() if v > 0.5} else 'no'}}}")
        lines.append("")


def _bios_readouts(lines):
    """The shared-reference and kNN readouts beyond the memory refit."""
    # Three stages the campaign computes that previously had no macro path:
    #   Shr / ShrFair  shared-reference logistic head (probe-shared): every
    #                  method fitted on the SAME held-out validation pool, which
    #                  removes the retained-data confound the memory refit
    #                  carries. ShrFair is the Kamiran-Calders reweighed head.
    #   Knn            non-parametric readout on that same pool, which isolates
    #                  readout type from fitting set.
    # Existence-guarded: these arrive with the n=10 campaign, and
    # `emit_numbers.py --check` is run before they land.
    shr_path = BIOS_AGG / "results_probe_shared_summary.csv"
    shrf_path = BIOS_AGG / "results_probe_shared_fair_summary.csv"
    knn_path = BIOS_AGG / "results_knn_shared_summary.csv"
    if not (shr_path.exists() or knn_path.exists() or shrf_path.exists()):
        return
    lines.append("% --- Bias in Bios, shared-reference readouts ---")
    srcs = []
    if shr_path.exists():
        srcs.append((_read(shr_path), "Shr"))
    if shrf_path.exists():
        srcs.append((_read(shrf_path), "ShrFair"))
    if knn_path.exists():
        srcs.append((_read(knn_path), "Knn"))
    cols = (("BalAcc", "BalAcc"), ("EO", "EO"),
            ("AP", "AccParity"), ("Worst", "WorstGroup"))
    for meth in sorted({m for src, _ in srcs for m in src}):
        if meth not in METHODS:
            continue
        for src, prefix in ((src, prefix) for src, prefix in srcs if meth in src):
            _emit_present(lines, f"Bi{METHODS[meth]}{prefix}", src[meth], cols)
    lines.append("")


def _repair_budget(lines):
    """The test-time repair-budget sweep and the disparity it restores."""
    # B=0 is the deployed head itself; the largest budget equals the replay
    # buffer (MEMORY_SIZE_PER_TASK * tasks), so the pair brackets the claim that
    # replay-sized data already suffices to repair a collapsed model.
    # Budgets are spelled as words -- LaTeX command names cannot contain digits.
    ttb_path = BIOS_AGG / "ttbudget_summary.csv"
    if not ttb_path.exists():
        return
    lines.append("% --- Bias in Bios, test-time repair budget ---")
    with ttb_path.open() as fh:
        ttb_rows = list(csv.DictReader(fh))
    budget_tag = {"0": "Deployed", "250": "Lo", "1000": "Mid", "4000": "Replay"}
    for r in ttb_rows:
        tag_b = budget_tag.get(r.get("budget", ""))
        if tag_b is None or r.get("method") not in METHODS:
            continue
        # EO is emitted alongside AP because it is the metric the deployed-head
        # table reports, so the repair sweep and the collapse artifact can be
        # quoted against each other without switching metrics mid-argument.
        _emit_present(lines, f"Bi{METHODS[r['method']]}Ttb{tag_b}", r,
                      (("BalAcc", "bal_acc"), ("AP", "acc_parity"), ("EO", "eo")))
    lines.append("")
    _repair_folds(lines, ttb_rows)


def _repair_folds(lines, ttb_rows):
    """How far repair moves the disparity a collapsed head hid, and where every method lands."""
    # Derived: what repair does to the disparity a collapsed head was hiding.
    # The claim the papers make from the sweep is that disparity is a property of
    # the task and the representation rather than of the method -- collapse makes
    # it unmeasurable, repair makes it measurable again, and every method lands in
    # the same place. That needs three numbers: the largest fold a collapsed
    # method moves by, and the spread every method converges into at replay size.
    if not ttb_rows:
        return
    by = {(r["method"], r["budget"]): r for r in ttb_rows}
    budgets = sorted({int(r["budget"]) for r in ttb_rows})
    b_lo, b_hi = str(budgets[0]), str(budgets[-1])
    folds, replay_eos = [], []
    for meth in METHODS:
        lo, hi = by.get((meth, b_lo)), by.get((meth, b_hi))
        if not lo or not hi:
            continue
        replay_eos.append(float(hi["eo_mean"]))
        # "Collapsed" means at the ~5/25 recency ceiling, which is the sense
        # the manuscripts use and which \CollapseNCollapsed counts. The 0.5
        # utility gate is a different threshold for a different job (whether
        # to report prediction-level fairness at all) and admits FaIRL, which
        # is degraded but not collapsed -- so it must not be reused here, or
        # the two counts would disagree inside the same paragraph.
        if float(lo["bal_acc_mean"]) < 0.30 and float(lo["eo_mean"]) > 0:
            folds.append(float(hi["eo_mean"]) / float(lo["eo_mean"]))
    if folds:
        lines.append("% --- Repair vs. the disparity collapse concealed ---")
        lines.append(f"\\newcommand{{\\BiTtbCollapsedEOFoldMax}}"
                     f"{{{max(folds):.1f}}}")
        lines.append(f"\\newcommand{{\\BiTtbCollapsedEOFoldMin}}"
                     f"{{{min(folds):.1f}}}")
        lines.append(f"\\newcommand{{\\BiTtbNCollapsed}}{{{len(folds)}}}")
        lines.append(f"\\newcommand{{\\BiTtbReplayEOLo}}"
                     f"{{{min(replay_eos):.3f}}}")
        lines.append(f"\\newcommand{{\\BiTtbReplayEOHi}}"
                     f"{{{max(replay_eos):.3f}}}")
        lines.append(f"\\newcommand{{\\BiTtbReplayEOSpread}}"
                     f"{{{max(replay_eos) - min(replay_eos):.3f}}}")
        lines.append("")


def _frozen_arm(lines):
    """The frozen-encoder robustness arm."""
    # Robustness control: BERT frozen, each method training only an MLP on cached
    # embeddings. The NCM column is emitted too, now that eval_ncm.py delegates
    # need_frozen_embeds to the factory; before that fix it read exactly 1/25 for
    # every method, joint retraining included, because a frozen encoder makes
    # those embeddings the model's input and every method saw the same
    # uninformative features.
    fz_head = BIOS_FROZEN_AGG / "results_test_summary.csv"
    fz_mem = BIOS_FROZEN_AGG / "results_retune_summary.csv"
    fz_ncm = BIOS_FROZEN_AGG / "results_ncm_full_summary.csv"
    if not (fz_head.exists() and fz_mem.exists()):
        return
    lines.append("% --- Frozen-encoder arm, Bias in Bios ---")
    fh, fm = _read(fz_head), _read(fz_mem)
    for meth in fh:
        if meth not in METHODS or meth not in fm:
            continue
        tag = METHODS[meth]
        _emit(lines, f"Frz{tag}HeadBalAcc",
              float(fh[meth]["BalAcc_mean"]), float(fh[meth]["BalAcc_std"]))
        _emit(lines, f"Frz{tag}MemBalAcc",
              float(fm[meth]["BalAcc_mean"]), float(fm[meth]["BalAcc_std"]))
    fn = _read(fz_ncm) if fz_ncm.exists() else {}
    for meth in (m for m in fn if m in METHODS):
        _emit(lines, f"Frz{METHODS[meth]}NCM",
              float(fn[meth]["BalAcc_mean"]), float(fn[meth]["BalAcc_std"]))
    lines.append("")


def _seed_means(path: Path, cols) -> dict[str, dict[str, tuple[float, float]]]:
    """method -> col -> (mean, sample sd) over the seeds of a per_seed.csv."""
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for meth in dict.fromkeys(r["method"] for r in rows):
        vals = {c: [float(r[c]) for r in rows if r["method"] == meth] for c in cols}
        out[meth] = {c: (sum(v) / len(v), sample_std(v)) for c, v in vals.items()}
    return out


def _bios_controls(lines):
    """The Bias in Bios reruns at 128 tokens (results/controls/, bios_controls.py)."""
    tok, col = CONTROLS / "tok128", CONTROLS / "collapse128"
    if not (tok / "per_seed.csv").exists():
        return
    lines.append("% --- Bias in Bios reruns at 128 tokens: tok128 ---")
    for meth, m in _seed_means(tok / "per_seed.csv", ("BalAcc", "EO")).items():
        _emit(lines, f"Tk{METHODS[meth]}HeadBalAcc", *m["BalAcc"])
        _emit(lines, f"Tk{METHODS[meth]}HeadEO", *m["EO"])
    for row in _read(tok / "comparisons.csv", key="comparison").values():
        tag = "Tk" + METHODS[row["comparison"].split(" - ")[0]]
        lines.append(f"\\newcommand{{\\{tag}NSeeds}}{{{row['n_seeds']}}}")
        for name, c in (("EODiff", "mean_diff"), ("TLo", "t_lo"), ("THi", "t_hi"),
                        ("BootLo", "boot_lo"), ("BootHi", "boot_hi")):
            lines.append(f"\\newcommand{{\\{tag}{name}}}{{{_fmt_bare(float(row[c]), 4)}}}")
        lines.append(f"\\newcommand{{\\{tag}NHigher}}{{{row['n_a_higher']}}}")
        lines.append(f"\\newcommand{{\\{tag}Outcome}}{{{row['outcome']}}}")
    if (col / "per_seed.csv").exists():
        lines.append("% --- Bias in Bios reruns at 128 tokens: collapse128 ---")
        cm = _seed_means(col / "per_seed.csv", ("BalAcc", "EO", "RefitBalAcc"))
        for meth, m in cm.items():
            _emit(lines, f"Cl{METHODS[meth]}HeadBalAcc", *m["BalAcc"])
            _emit(lines, f"Cl{METHODS[meth]}HeadEO", *m["EO"])
            _emit(lines, f"Cl{METHODS[meth]}MemBalAcc", *m["RefitBalAcc"])
        out = _read(col / "outcomes.csv")
        lines.append(f"\\newcommand{{\\ClNSeeds}}{{{next(iter(out.values()))['n_seeds']}}}")
        for name, c, f in (("HeadBalAccMin", "balacc_min", min), ("HeadBalAccMax", "balacc_max", max),
                           ("MemBalAccMin", "refit_balacc_min", min), ("MemBalAccMax", "refit_balacc_max", max)):
            lines.append(f"\\newcommand{{\\Cl{name}}}{{{_fmt_bare(f(float(r[c]) for r in out.values()))}}}")
    lines.append("")


def _surrogate_alignment(lines):
    """How well each surrogate's ranking matches the evaluation metric."""
    lines.append("% --- Surrogate alignment (Spearman rho) ---")
    for label, path in (("Sp", SPURIOUS_DIAG / "surrogate_alignment.csv"),
                        ("BiAll", BIOS_DIAG / "surrogate_alignment.csv"),
                        ("BiNd", BIOS_DIAG / "surrogate_alignment_nondegenerate.csv")):
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            surr = "Cond" if row["surrogate"] == "loss_gap_cond" else "Uncond"
            metric = row["metric"].replace("_", "").capitalize()
            scope = "Pooled" if row["scope"] == "pooled" else "Within"
            name = f"Rho{label}{surr}{metric}{scope}"
            lines.append(
                f"\\newcommand{{\\{name}}}{{{float(row['rho']):.3f}}}")
            lines.append(f"\\newcommand{{\\{name}N}}{{{row['n']}}}")
    lines.append("")


def _runtime(lines):
    """Per-method runtime and the projection methods' overhead."""
    lines.append("% --- Runtime overhead ---")
    for label, path in (("Sp", SPURIOUS_AGG / "runtime_summary.csv"),
                        ("Bi", BIOS_AGG / "runtime_summary.csv")):
        rt = _read(path)
        for meth, row in ((m, r) for m, r in rt.items() if r.get("overhead_ratio_mean")):
            tag = METHODS[meth]
            mean = float(row["overhead_ratio_mean"])
            std = float(row["overhead_ratio_std"])
            lines.append(
                f"\\newcommand{{\\Rt{label}{tag}}}"
                f"{{{mean:.2f}{{\\tiny$\\pm${std:.2f}}}}}")
            lines.append(
                f"\\newcommand{{\\Rt{label}{tag}n}}{{{mean:.2f}}}")
        # Deliberately no single FSW/DER++ ratio macro. That number is not a
        # portable property of the method -- it moved ~100x between two
        # environments at fixed configuration -- so the manuscripts report the
        # range from environment_sensitivity.csv instead. Emitting a lone ratio
        # here would invite the withdrawn claim back in.
    lines.append("")


def _bert_learning_rates(lines):
    """The per-method BERT learning rates in Bias in Bios's config.py."""
    lines.append("% --- Per-method BIOS BERT learning rates (from config.py) ---")
    cfg = (ROOT / "clea" / "bios" / "config.py").read_text()
    lr_keys = {
        "Joint": "JOINT_BERT_LR", "Finetune": "FINETUNE_BERT_LR",
        "Agem": "AGEM_BERT_LR", "Groupdro": "GROUPDRO_BERT_LR",
        "Derpp": "DERPP_BERT_LR", "Fairl": "FAIRL_BERT_LR",
        "Fsw": "FSW_BERT_LR", "Fairgem": "FAIRGEM_BERT_LR",
        "Fairderpp": "FAIRDERPP_BERT_LR",
    }
    lrs = []
    for tag, key in lr_keys.items():
        m = re.search(rf"^{key}\s*=\s*([\d.eE+\-]+)", cfg, re.M)
        if not m:
            continue
        v = float(m.group(1))
        lrs.append(v)
        mant, exp = f"{v:.2e}".split("e")
        lines.append(f"\\newcommand{{\\BertLr{tag}}}"
                     f"{{${mant}{{\\times}}10^{{{int(exp)}}}$}}")
    lines.append(f"\\newcommand{{\\BertLrSpread}}{{{max(lrs) / min(lrs):.0f}}}")
    lines.append("")


def _replication(lines):
    """The cross-platform replication shifts."""
    repl_path = SPURIOUS_DIAG / "replication_summary.csv"
    if not repl_path.exists():
        return
    lines.append("% --- Independent replication on a second platform ---")
    repl = _read(repl_path)
    shifts = []
    for meth, row in repl.items():
        tag = METHODS[meth]
        for lab in ("BalAcc", "AccParity", "EO", "WorstGroup"):
            _emit(lines, f"Rep{tag}{lab}",
                  float(row[f"{lab}_mean"]), float(row[f"{lab}_std"]))
            shifts.append(abs(float(row[f"{lab}_shift_vs_released"])))
    lines.append(f"\\newcommand{{\\RepMaxShift}}{{{max(shifts):.3f}}}")
    others = [s for meth, row in repl.items() if meth != "fsw"
              for lab in ("BalAcc", "AccParity", "EO", "WorstGroup")
              for s in [abs(float(row[f"{lab}_shift_vs_released"]))]]
    lines.append(f"\\newcommand{{\\RepMaxShiftExFsw}}{{{max(others):.3f}}}")
    lines.append(f"\\newcommand{{\\RepFswAPShift}}"
                 f"{{{abs(float(repl['fsw']['AccParity_shift_vs_released'])):.3f}}}")
    lines.append("")


# Arm names carry numerals (fair_gem_cycles_1, fair_derpp_mem_1600), but a
# LaTeX control sequence is letters only -- \newcommand{\XMem200} does not
# define \XMem200, it fails and takes the rest of the run with it. Spell the
# digits out, one word per digit, so the mapping stays injective.
_DIGIT_WORD = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
               "5": "Five", "6": "Six", "7": "Seven", "8": "Eight",
               "9": "Nine"}


def _arm_tag(name: str) -> str:
    """An arm name as letters only: CamelCase, each digit spelled out."""
    tag = "".join(part.capitalize() for part in name.split("_"))
    return "".join(_DIGIT_WORD.get(ch, ch) for ch in tag)


def _ablation_arms(lines):
    """The ablation arms the appendix quotes."""
    # The appendix quotes individual arms in prose. They moved with the campaign
    # rerun, so they need macros for the same reason the main table did.
    abl_path = SPURIOUS_AGG / "results_ablations_summary.csv"
    if not abl_path.exists():
        return
    lines.append("% --- Ablation arms (results_ablations_summary.csv) ---")
    for meth, row in _read(abl_path).items():
        _emit_present(lines, f"Ab{_arm_tag(meth)}", row,
                      (("BalAcc", "BalAcc"), ("AP", "AccParity"),
                       ("FBWT", "F-BWT"), ("AccBWT", "Acc-BWT")))
    lines.append("")


def _sensitivity_arms(lines):
    """The sensitivity arms the appendix quotes."""
    sens_path = SPURIOUS_DIAG / "sensitivity_summary.csv"
    if not sens_path.exists():
        return
    lines.append("% --- Sensitivity arms (sensitivity_summary.csv) ---")
    for arm, row in _read(sens_path, key="arm").items():
        tag = _arm_tag(arm)
        for suffix, col in (("BalAcc", "BalAcc"), ("AP", "AccParity")):
            _emit(lines, f"Sn{tag}{suffix}",
                  float(row[f"{col}_mean"]), float(row[f"{col}_std"]))
    lines.append("")


def _sweep_endpoints(lines):
    """The k=0 and k=4 ends of the fairness-strength sweep."""
    # The results section quotes the k=0 and k=4 ends of the paired sweep. Those
    # were the last hand-typed result numbers in the manuscripts and they had
    # gone stale against the ten-seed aggregate, so they are generated now.
    tr_path = SPURIOUS_AGG / "tradeoff_curves_agg.csv"
    if not tr_path.exists():
        return
    lines.append("% --- Fairness-strength sweep endpoints "
                 "(tradeoff_curves_agg.csv) ---")
    with tr_path.open() as fh:
        by_key = {(row["method"], float(row["scale"])): row for row in csv.DictReader(fh)}
    ends = {0.0: "KZero", 4.0: "KFour"}
    for (method, scale), row in sorted(by_key.items()):
        label, tag = ends.get(scale), METHODS.get(method)
        if label is None or tag is None:
            continue
        for suffix, col in (("BalAcc", "bal"), ("AP", "acc_parity"),
                            ("EO", "eo"), ("Worst", "worst")):
            _emit(lines, f"Tr{tag}{label}{suffix}",
                  float(row[f"{col}_mean"]), float(row[f"{col}_std"]))
    lines.append("")


def _fsw_reference(lines):
    """FSW at the reference paper's fixed setting."""
    ref_path = SPURIOUS_DIAG / "fsw_reference_summary.csv"
    if not ref_path.exists():
        return
    lines.append("% --- FSW at the reference paper's fixed setting ---")
    with ref_path.open() as fh:
        row = next(csv.DictReader(fh))
    for suffix, col in (("BalAcc", "BalAcc"), ("AP", "AccParity"),
                        ("EO", "EO"), ("Worst", "WorstGroup")):
        _emit(lines, f"FswRef{suffix}",
              float(row[f"{col}_mean"]), float(row[f"{col}_std"]))
    lines.append("")


def _refit_gap(lines, mem):
    """How close the memory refit comes to joint training."""
    # "the refit recovers to within X of joint training" is a claim about a
    # difference, so derive it rather than typing it in three venues.
    gap = float(mem["joint_retrain"]["BalAcc_mean"]) - float(mem["fair_gem"]["BalAcc_mean"])
    lines.append("% --- Memory-refit recovery gap vs joint training ---")
    lines.append(f"\\newcommand{{\\BiRefitGapToJoint}}{{{_round(gap, 3)}}}")
    lines.append("")


def _norm_study(lines):
    """The normalisation study."""
    norm_path = SPURIOUS_DIAG / "norm_study.csv"
    if not norm_path.exists():
        return
    lines.append("% --- Normalization study (per condition, retuned) ---")
    with norm_path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        cond = r["condition"].replace("-", "").capitalize()
        meth = METHODS.get(r["method"])
        if meth is None:
            continue
        for suffix, col in (("BalAcc", "BalAcc"), ("AP", "AccParity")):
            _emit(lines, f"Nrm{cond}{meth}{suffix}",
                  float(r[f"{col}_mean"]), float(r[f"{col}_std"]))
    # The spread across conditions is the study's actual claim.
    for meth, tag in (("fair_gem", "Fairgem"), ("fair_derpp", "Fairderpp")):
        aps = [float(r["AccParity_mean"]) for r in rows if r["method"] == meth]
        if aps:
            lines.append(f"\\newcommand{{\\NrmSpread{tag}Lo}}{{{_round(min(aps), 3)}}}")
            lines.append(f"\\newcommand{{\\NrmSpread{tag}Hi}}{{{_round(max(aps), 3)}}}")
    lines.append("")


def _campaign_compute(lines, spur, _bios_n):
    """Recorded wall-clock for both campaigns."""
    rt_sp = _read(SPURIOUS_AGG / "runtime_summary.csv")
    serial = sum(float(r["total_seconds_mean"]) for r in rt_sp.values())
    n_sp = int(spur["der_pp"]["n_seeds"])
    lines.append("% --- Campaign compute (this environment) ---")
    lines.append(f"\\newcommand{{\\SpCampaignCpuHours}}"
                 f"{{{serial * n_sp / 3600:.2f}}}")
    # Same figure for the Bias-in-Bios sweep, so the checklist quotes recorded
    # wall-clock rather than a remembered one. Training only: the tuning budget
    # is not in runtime_summary.csv and is described separately.
    rt_bi_path = BIOS_AGG / "runtime_summary.csv"
    if rt_bi_path.exists():
        rt_bi = _read(rt_bi_path)
        serial_bi = sum(float(r["total_seconds_mean"]) for r in rt_bi.values())
        n_bi = int(_bios_n)
        lines.append(f"\\newcommand{{\\BiCampaignGpuHours}}"
                     f"{{{serial_bi * n_bi / 3600:.1f}}}")
    lines.append("")


def _environment_sensitivity(lines):
    """How much FSW's LP cost moves between environments."""
    env_path = SPURIOUS_DIAG / "environment_sensitivity.csv"
    if env_path.exists():
        lines.append("% --- Runtime across two environments (LP backend) ---")
        env = _read(env_path)
        fsw_row = env["fsw"]
        lines.append(f"\\newcommand{{\\EnvAFswOverDerpp}}"
                     f"{{{float(fsw_row['env_a_over_derpp']):.0f}}}")
        lines.append(f"\\newcommand{{\\EnvBFswOverDerpp}}"
                     f"{{{float(fsw_row['env_b_over_derpp']):.2f}}}")
        lines.append(f"\\newcommand{{\\EnvFswRatio}}"
                     f"{{{float(fsw_row['ratio_of_ratios']):.0f}}}")
        others = [float(r["ratio_of_ratios"]) for m, r in env.items() if m != "fsw"]
        lines.append(f"\\newcommand{{\\EnvOtherMaxRatio}}{{{max(others):.1f}}}")
        lines.append("")


def _derived_prose(lines, spur, head):
    """Differences, ratios and seed counts the prose states."""
    lines.append("% --- Derived, used in prose ---")
    agem_ap = float(spur["agem"]["AccParity_mean"])
    derpp_ap = float(spur["der_pp"]["AccParity_mean"])
    fg_ap = float(spur["fair_gem"]["AccParity_mean"])
    fd_ap = float(spur["fair_derpp"]["AccParity_mean"])
    lines.append(f"\\newcommand{{\\SpFairgemFold}}{{{agem_ap / fg_ap:.1f}}}")
    lines.append(f"\\newcommand{{\\SpFairderppFold}}{{{derpp_ap / fd_ap:.1f}}}")
    agem_fb = float(spur["agem"]["F-BWT_mean"])
    derpp_fb = float(spur["der_pp"]["F-BWT_mean"])
    fg_fb = float(spur["fair_gem"]["F-BWT_mean"])
    fd_fb = float(spur["fair_derpp"]["F-BWT_mean"])
    lines.append(f"\\newcommand{{\\SpFairgemFbFold}}{{{agem_fb / fg_fb:.1f}}}")
    lines.append(f"\\newcommand{{\\SpFairderppFbFold}}{{{derpp_fb / fd_fb:.1f}}}")
    # DER++ gap to two places: the headline figure in every abstract.
    lines.append(f"\\newcommand{{\\SpDerppAPtwo}}{{{derpp_ap:.2f}}}")
    # Seed counts, in numeral and word form. Prose says "over \\NSeedsSpuriousW
    # seeds", so a campaign rerun cannot leave a stale "five" behind -- which is
    # exactly what happened when the main study went from five seeds to ten.
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
             8: "eight", 9: "nine", 10: "ten", 15: "fifteen", 20: "twenty"}
    for tag, n in (("Spurious", int(spur["der_pp"]["n_seeds"])),
                   ("Bios", int(head["derpp"]["n_seeds"]))):
        lines.append(f"\\newcommand{{\\NSeeds{tag}}}{{{n}}}")
        lines.append(f"\\newcommand{{\\NSeeds{tag}W}}{{{words.get(n, str(n))}}}")
    # Sub-studies that keep their own budgets and are not pooled with the main
    # campaign; each is reported with its own count.
    for name, path, col in (("Sensitivity", SPURIOUS_DIAG / "sensitivity_summary.csv", "n_seeds"),
                            ("Norm", SPURIOUS_DIAG / "norm_study.csv", "n_seeds"),
                            ("FswRef", SPURIOUS_DIAG / "fsw_reference_summary.csv", "n_seeds"),
                            # The reference environment in the two-environment
                            # cost comparison is a preserved snapshot from the
                            # five-seed era; the other side is the current
                            # ten-seed campaign. So the ~122x ratio is computed
                            # across a mismatched seed basis, which reached every
                            # abstract undisclosed. Emitted so the papers can
                            # state which side is which.
                            ("EnvRef", SPURIOUS_DIAG / "runtime_reference_environment.csv",
                             "n_seeds")):
        if not path.exists():
            continue
        with path.open() as fh:
            vals = sorted({int(r[col]) for r in csv.DictReader(fh) if r.get(col)})
        if len(vals) == 1:
            lines.append(f"\\newcommand{{\\NSeeds{name}}}{{{vals[0]}}}")
            lines.append(f"\\newcommand{{\\NSeeds{name}W}}{{{words.get(vals[0], str(vals[0]))}}}")
    lines.append("")


def _audit_counts(lines):
    """The provenance machinery's own counts (macros, venues, ledger rows)."""
    # The metascience version reports what the provenance machinery costs, in
    # counts. Those were hand-typed and the macro count had already gone stale
    # (1,693 against an actual 1,995), which is the exact failure mode that
    # section is about -- so they are generated.
    #
    # Counted before this block is appended and labelled "result macros", so the
    # four meta macros below are correctly excluded rather than creating a
    # self-referential count.
    n_result_macros = sum(1 for l in lines if l.startswith("\\newcommand"))
    lines.append("% --- Auditability counts (self-description) ---")
    lines.append(f"\\newcommand{{\\AuditNMacros}}"
                 f"{{{n_result_macros:,}}}".replace(",", "{,}"))
    # Distinct submissions, not directories: a dir named "<other>-<suffix>" where
    # "<other>" is also a venue is a length variant of it (e.g. ttcl-short), and
    # only one of the pair is submitted. Counting directories would have made the
    # metascience paper claim seven versions of itself.
    _dirs = sorted(VENUES)
    n_venues = sum(1 for d in _dirs
                   if not any(d.startswith(o + "-") for o in _dirs if o != d))
    words = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
    lines.append(f"\\newcommand{{\\AuditNVenues}}{{{n_venues}}}")
    lines.append(f"\\newcommand{{\\AuditNVenuesW}}"
                 f"{{{words.get(n_venues, str(n_venues))}}}")
    for name, path in (("Tables", AUDIT / "table_audit.csv"),
                       ("Claims", AUDIT / "claim_check.csv")):
        if not path.exists():
            continue
        with path.open() as fh:
            n = sum(1 for _ in csv.DictReader(fh))
        lines.append(f"\\newcommand{{\\AuditN{name}}}{{{n}}}")
    # The ledger's honesty check: how many rows are not 'ready'.
    ta = AUDIT / "table_audit.csv"
    if ta.exists():
        with ta.open() as fh:
            rows = list(csv.DictReader(fh))
        n_bad = sum(1 for r in rows if r.get("status") != "ready")
        lines.append(f"\\newcommand{{\\AuditNIncomplete}}{{{n_bad}}}")
    lines.append("")


def build() -> str:
    """paper/numbers.tex: every number the manuscripts report, as a macro."""
    lines: list[str] = [
        "% paper/numbers.tex",
        "% GENERATED by evaluation/emit_numbers.py -- do not edit by hand.",
        "% Regenerate after any change to the frozen result artifacts, then run",
        "%   python evaluation/emit_numbers.py --check",
        "%",
        "% Macro naming: \\Sp<Method><Metric> / \\Bi<Method><Metric> for a table cell",
        "% (mean with sd), and the same name suffixed 'n' for the bare mean in prose.",
        "",
    ]

    spur = _spurious_main_table(lines)
    head, mem, _bios_n = _bios_main_heads(lines)
    _truncation_budget(lines)
    _token_budget_probe(lines)
    _utility_gate(lines, head)
    _bios_readouts(lines)
    _repair_budget(lines)
    _frozen_arm(lines)
    _bios_controls(lines)
    _surrogate_alignment(lines)
    _runtime(lines)
    _bert_learning_rates(lines)
    _replication(lines)
    _ablation_arms(lines)
    _sensitivity_arms(lines)
    _sweep_endpoints(lines)
    _fsw_reference(lines)
    _refit_gap(lines, mem)
    _norm_study(lines)
    _campaign_compute(lines, spur, _bios_n)
    _environment_sensitivity(lines)
    _derived_prose(lines, spur, head)
    _audit_counts(lines)

    return "\n".join(lines) + "\n"


def _argv_guard(known: set[str]) -> int | None:
    """Reject unknown flags, and answer --help without doing the work.

    These tools test for their flags with `in sys.argv`, so anything else was
    ignored: `emit_numbers.py --help` regenerated a tracked file instead of
    printing usage. Returns an exit code to use, or None to continue.
    """
    args = sys.argv[1:]
    if {"-h", "--help"} & set(args):
        print((__doc__ or "").strip())
        return 0
    unknown = [a for a in args if a.startswith("-") and a not in known]
    if unknown:
        print(f"unrecognised option(s): {' '.join(unknown)}", file=sys.stderr)
        print(f"known: {' '.join(sorted(known)) or '(none)'}", file=sys.stderr)
        return 2
    return None


def main() -> int:
    """Write paper/numbers.tex, or with --check diff a fresh build against it."""
    rc = _argv_guard({"--check"})
    if rc is not None:
        return rc
    text = build()
    if "--check" in sys.argv:
        if not OUT.exists():
            print(f"MISSING {OUT.relative_to(ROOT)} -- run evaluation/emit_numbers.py")
            return 1
        current = OUT.read_text()
        if current == text:
            n = sum(1 for line in text.splitlines()
                    if line.startswith("\\newcommand"))
            print(f"numbers.tex is current ({n} macros).")
            return 0
        diff = difflib.unified_diff(
            current.splitlines(), text.splitlines(),
            fromfile="committed", tofile="regenerated", lineterm="", n=1)
        print("numbers.tex is STALE -- regenerate with evaluation/emit_numbers.py")
        for line in list(diff)[:60]:
            print(line)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    n = sum(1 for line in text.splitlines() if line.startswith("\\newcommand"))
    print(f"Wrote {OUT.relative_to(ROOT)} ({n} macros).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
