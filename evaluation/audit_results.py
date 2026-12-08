#!/usr/bin/env python3
"""Check every reported table's artifacts; write table_audit, claim_check, mechanism_diagnostics and
probe_diagnostics CSVs under results/audit/. --strict exits 1 when a table is incomplete.

    python evaluation/audit_results.py --expected-seeds 0 1 2 3 4 5 6 7 8 9 [--benchmark spurious|bios] [--strict]
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import csv_text, read_csv
from emit_sensitivity_summary import ARMS as SENSITIVITY_ARMS  # noqa: E402
from clea.paths import AUDIT, BIOS, BIOS_AGG, BIOS_DIAG, ROOT, SPURIOUS, SPURIOUS_AGG, SPURIOUS_DIAG

METHODS = {  # each suite's methods in table order; Spurious keeps DER++'s legacy key der_pp
    "spurious": ("joint_retrain", "finetune", "agem", "der_pp", "group_dro", "fairl", "fsw", "fair_gem", "fair_derpp"),
    "bios": ("joint_retrain", "finetune", "agem", "derpp", "group_dro", "fairl", "fsw", "fair_gem", "fair_derpp"),
}
BENCHMARK_METHODS = {b: set(ms) for b, ms in METHODS.items()}
OURS = {"fair_gem", "fair_derpp"}
BASELINES = set().union(*METHODS.values()) - OURS
EO_PENALTY = 0.75  # tune.py's selection objective: bal_acc - EO_PENALTY * accuracy-parity gap
ORACLE = "joint_retrain"
TUNING = {  # benchmark: (studies, tune.py's TUNE_VERSION, trial budget)
    "spurious": ({"GroupDRO", "DER++", "FAIRL", "FSW", "FAIR-GEM", "Fair-DER++", "FAIR-GEM-SGD", "Fair-DER++-SGD"},
                 "v8", 15),
    "bios": ({"Joint Retrain", "Fine-tune", "A-GEM", "GroupDRO", "DER++", "FaIRL", "FSW", "FAIR-GEM", "Fair-DER++"},
             "v6-bios-bert", 20),
}
ABLATION_VARIANTS = {
    *(f"{m}_{v}" for m in ("fair_gem", "fair_derpp") for v in ("static_eps", "avg_grad", "uniform_memory")),
    "fair_gem_topk_dro",
    *(f"{m}_{p}_{level}" for m in ("fair_gem", "fair_derpp") for p in ("alpha", "beta") for level in ("low", "high")),
}
TRADEOFF_SCALES = {"fair_derpp": {0.0, 0.25, 0.5, 1.0, 2.0, 4.0}, "fair_gem": {0.0, 0.25, 0.5, 1.0, 2.0, 4.0},
                   "fsw": {0.25, 0.5, 1.0, 2.0, 4.0}}
FINITE_SUMMARY = ("BalAcc_mean", "BalAcc_std", "AccParity_mean", "AccParity_std")
METRICS = {  # label: (results key, better direction)
    "spurious": {"BalAcc": ("bal_acc", "up"), "Acc-BWT": ("acc_bwt", "up"), "AccParity": ("eo", "down"),
                 "TopRate": ("dp", "down"), "F-BWT": ("fair_bwt", "up"), "EO": ("eo_true", "down"),
                 "WorstGroup": ("worst_group", "up")},
    "bios": {"BalAcc": ("bal_acc", "up"), "WorstGroup": ("worst_group", "up"), "TPRGap": ("tpr", "down"),
             "EO": ("eo", "down"), "DP": ("dp", "down"), "AccParity": ("acc_parity", "down")},
}
BWT_KEYS = {"acc_bwt", "fair_bwt"}  # BWT comes from per-seed summaries, never a [T, T] matrix
SEED_NOTES = {"tuning": "equal_budget_validation_search", "sensitivity": "arm_specific_cross_seed",
              "tradeoff": "paired_strength_sweep", "pilot": "validation_only_decision_pilot",
              "reference": "fixed_config_sensitivity", "diagnostic": "per_seed_diagnostics",
              "runtime": "in_run_wall_clock", "aggregate": "cross_seed"}
MAIN_METRICS = "BalAcc; WorstGroup; TPR; EO; DP; AccParity"
MECHANISM = dict(table="mechanism diagnostics", files=["mechanism_diagnostics.csv"], scope="results",
                 kind="diagnostic",
                 protocol="per-training-task projection activation and safety-gradient stability",
                 metrics="projection rates; loss-gap quantiles; worst/best group switch rates")
TUNING_TABLE = dict(table="hyperparameter selection", files=["tuning_summary.csv"], kind="tuning",
                    protocol="equal trial budget and common validation objective",
                    metrics="trial budget; completed trials; validation score; selected parameters")
RUNTIME_METRICS = "total training seconds; FAIR-GEM/A-GEM and Fair-DER++/DER++ ratios"
# The rows of table_audit.csv, in order; kind picks the checker (default: a cross-seed aggregate).
TABLES = [
    dict(TUNING_TABLE, benchmark="spurious", source_script="scripts/spurious/tune.py"),
    dict(benchmark="spurious", table="FSW fixed-configuration sensitivity",
         protocol="five-seed reference configuration; not used for selection",
         source_script="scripts/spurious/train.py; evaluation/spurious/aggregate.py",
         files=["fsw_reference_summary.csv"], scope="diagnostics",
         metrics="BalAcc; AccParity; EO; WorstGroup", kind="reference"),
    dict(benchmark="spurious", table="main continual-learning table",
         protocol="multi-seed lower-triangular evaluation; final-row metrics plus BWT",
         source_script="scripts/spurious/train.py; evaluation/spurious/aggregate.py",
         files=["results_agg.npz", "results_summary.csv"],
         metrics="BalAcc; Acc-BWT; AccParity; TopRate; F-BWT; EO; WorstGroup"),
    dict(benchmark="spurious", table="final-row view of the main table (no independent information)",
         protocol="final-model row extracted from results.npz; NOT a separate evaluation",
         source_script="scripts/spurious/train.py --reeval (view writer); evaluation/spurious/aggregate.py --test",
         files=["results_test_agg.npz", "results_test_summary.csv"],
         metrics="BalAcc; AccParity; TopRate; EO; WorstGroup"),
    dict(benchmark="spurious", table="ablation table",
         protocol="same task stream and memory budget; one factor changed per variant",
         source_script="scripts/spurious/run_ablations.py",
         files=["results_ablations_agg.npz", "results_ablations_summary.csv"], metrics="BalAcc; AccParity; TopRate"),
    dict(benchmark="spurious", table="fairness-control tradeoff curves",
         protocol="paired five-seed multiplier sweep around each selected configuration",
         source_script="scripts/spurious/sweep_tradeoff.py; evaluation/spurious/aggregate.py --tradeoff",
         files=["tradeoff_curves_agg.csv"], metrics="BalAcc; AccParity; EO; WorstGroup; control scale",
         kind="tradeoff"),
    dict(benchmark="spurious", table="projection-cycle, buffer-size, and SGD sensitivity",
         protocol="arm-specific multi-seed controls; no retuning",
         source_script="scripts/spurious/run_ablations.py; evaluation/spurious/aggregate.py",
         files=["sensitivity_summary.csv"], scope="diagnostics",
         metrics="BalAcc; AccParity; arm-specific seed count", kind="sensitivity"),
    dict(MECHANISM, benchmark="spurious", source_script="scripts/spurious/train.py"),
    dict(benchmark="spurious", table="training overhead",
         protocol="per-method wall time collected inside the same final training runs",
         source_script="scripts/spurious/train.py; evaluation/spurious/aggregate.py",
         files=["runtime_summary.csv"], metrics=RUNTIME_METRICS, kind="runtime"),
    dict(TUNING_TABLE, benchmark="bios", source_script="scripts/bios/tune.py"),
    dict(benchmark="bios", table="label-conditioned surrogate decision pilot",
         protocol="validation-only equal-budget pilot with a predeclared stop rule",
         source_script="scripts/bios/tune.py; scripts/bios/pilot_eo_probe.py",
         files=["pilot_conditional.csv", "pilot_conditional_trials.csv", "pilot_eo_probe.csv"],
         scope="diagnostics", metrics="validation score; BalAcc; AccParity; EO; decision", kind="pilot"),
    dict(benchmark="bios", table="deployed-head table",
         protocol="class-incremental BIOS checkpoint evaluated with the deployed linear head",
         source_script="scripts/bios/train.py --reeval",
         files=["results_test_agg.npz", "results_test_summary.csv"], metrics=MAIN_METRICS),
    dict(benchmark="bios", table="encoder-probe diagnostic table",
         protocol="post-hoc encoder linear-probe diagnostics; not deployed-head performance",
         source_script="scripts/bios/retune_head.py",
         files=["results_retune_agg.npz", "results_retune_summary.csv",
                "results_retune_fair_agg.npz", "results_retune_fair_summary.csv"], metrics=MAIN_METRICS),
    dict(benchmark="bios", table="head-free diagnostics", protocol="nearest-class-mean and gender-leakage probes",
         source_script="scripts/bios/eval_ncm.py; scripts/bios/probe_leakage.py",
         files=["probe_diagnostics.csv"], metrics="NCM accuracy/fairness; representation leakage",
         scope="results", kind="diagnostic"),
    dict(MECHANISM, benchmark="bios", source_script="scripts/bios/train.py"),
    dict(benchmark="bios", table="training overhead",
         protocol="per-method wall time collected inside the same final H100 runs",
         source_script="scripts/bios/train.py; evaluation/bios/aggregate.py",
         files=["runtime_summary.csv"], metrics=RUNTIME_METRICS, kind="runtime"),
]
# Each benchmark's directories (clea/paths.py), taken relative to --root so the audit can run on a copy.
SUITE_DIRS = {"spurious": {"runs": SPURIOUS, "aggregates": SPURIOUS_AGG, "diagnostics": SPURIOUS_DIAG},
              "bios": {"runs": BIOS, "aggregates": BIOS_AGG, "diagnostics": BIOS_DIAG}}
BENCH_ORDER = {"spurious": 0, "bios": 1}


def _code_dir(root: Path, benchmark: str, kind: str = "runs") -> Path:
    return root / SUITE_DIRS[benchmark][kind].relative_to(ROOT)


def _read_csv(path: Path) -> list[dict]:
    """The rows of a CSV, or [] when it is absent (the audit reports absence itself)."""
    return read_csv(path) if path.exists() else []


def _fmt(x) -> str:
    """x to 6 significant digits; "" for None or NaN; non-numbers unchanged."""
    if x is None:
        return ""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "" if math.isnan(v) else f"{v:.6g}"


def _finite(text) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def _final_mean(matrix: np.ndarray) -> float:
    """Mean of the final row of a lower-triangular [T, T] accuracy matrix."""
    t = matrix.shape[0] - 1
    return float(np.nanmean(matrix[t, : t + 1]))


def _campaign_seeds(agg: Path) -> int:
    return int(_read_csv(agg / "results_summary.csv")[0]["n_seeds"])


# ---- claim_check.csv ----

def _summary_rows(root: Path, benchmark: str) -> list[dict]:
    """One row per (method, metric) from the benchmark's per-seed summary CSV."""
    return [{"method": row["method"], "metric": name, "mean": float(row[f"{name}_mean"]),
             "std": float(row[f"{name}_std"]), "n_seeds": int(row["n_seeds"])}
            for row in _read_csv(_code_dir(root, benchmark, "aggregates") / {"spurious": "results_summary.csv", "bios": "results_test_summary.csv"}[benchmark])
            for name in [c.removesuffix("_mean") for c in row if c.endswith("_mean")]]


def _claim_verdict(m_mean, c_mean, m_std, c_std, direction, n_seeds):
    """(delta in the better direction, verdict); |delta| > sqrt(sd1² + sd2²) is descriptive, not a paired test."""
    delta = m_mean - c_mean if direction == "up" else c_mean - m_mean
    if math.isnan(delta) or n_seeds < 3 or math.isnan(m_std) or math.isnan(c_std):
        return delta, "descriptive_only"
    pooled = math.sqrt(m_std ** 2 + c_std ** 2)
    return delta, "clear_better" if delta > pooled else "clear_worse" if delta < -pooled else "overlap"


def _comparators(methods: dict, direction: str) -> list[tuple[str, str]]:
    """(label, method): the best baseline other than joint training, then joint training."""
    pool = {m: r["mean"] for m, r in methods.items() if m in BASELINES - {ORACLE} and np.isfinite(r["mean"])}
    sign = 1 if direction == "up" else -1
    best = [("best_baseline", max(pool, key=lambda m: sign * pool[m]))] if pool else []
    return best + ([("joint_retrain", ORACLE)] if ORACLE in methods else [])


def _claim_rows(benchmark: str, metric: str, direction: str, methods: dict) -> list[dict]:
    rows = []
    for method, (comp_label, comp) in itertools.product(sorted(OURS & methods.keys()),
                                                        _comparators(methods, direction)):
        m, c = methods[method], methods[comp]
        n = min(m["n_seeds"], c["n_seeds"])
        delta, verdict = _claim_verdict(m["mean"], c["mean"], m["std"], c["std"], direction, n)
        rows.append({"benchmark": benchmark, "metric": metric, "direction": direction, "method": method,
                     "comparator": comp_label, "comparator_method": comp,
                     "method_mean": _fmt(m["mean"]), "method_std": _fmt(m["std"]),
                     "comparator_mean": _fmt(c["mean"]), "comparator_std": _fmt(c["std"]),
                     "delta_in_better_direction": _fmt(delta), "n_seeds": n, "verdict": verdict})
    return rows


def write_claim_check(root: Path, benchmarks: set[str]) -> Path:
    rows = []
    for benchmark in (b for b in BENCH_ORDER if b in benchmarks):
        by_metric = {}
        for row in _summary_rows(root, benchmark):
            by_metric.setdefault(row["metric"], {})[row["method"]] = row
        rows += [r for metric, methods in by_metric.items() if metric in METRICS[benchmark]
                 for r in _claim_rows(benchmark, metric, METRICS[benchmark][metric][1], methods)]
    return _write_audit(root, "claim_check.csv", rows, benchmarks, [
        "benchmark", "metric", "direction", "method", "comparator", "comparator_method", "method_mean",
        "method_std", "comparator_mean", "comparator_std", "delta_in_better_direction", "n_seeds", "verdict"])


# ---- table_audit.csv: one checker per table kind, each returning (issues, seeds) ----

def _flags(*checks) -> list[str]:
    """The messages of the (failed, message) pairs that failed."""
    return [msg for failed, msg in checks if failed]


def _tuning_issues(path: Path, benchmark: str) -> list[str]:
    rows = [row for row in _read_csv(path) if row["benchmark"] == benchmark]
    expected, version, budget = TUNING[benchmark]
    methods = {row["method"] for row in rows}
    budgets = {int(row["trial_budget"]) for row in rows}
    objectives = {row["objective"] for row in rows}
    incomplete = [row["method"] for row in rows if row["completed_trials"] != row["trial_budget"]]
    versions = {row["tune_version"] for row in rows}
    memories = {int(row["memory_per_task"]) for row in rows}
    return _flags((expected - methods, f"missing tuning studies {sorted(expected - methods)}"),
                  (methods - expected, f"unexpected tuning studies {sorted(methods - expected)}"),
                  (budgets != {budget}, f"trial budget expected={budget} got={sorted(budgets)}"),
                  (objectives != {f"bal_acc - {EO_PENALTY} * accuracy_parity_gap"}, f"tuning objective mismatch {sorted(objectives)}"),
                  (incomplete, f"incomplete tuning studies {sorted(incomplete)}"),
                  (versions != {version}, f"tune version expected={version} got={sorted(versions)}"),
                  (memories != {800}, f"memory budget expected=800 got={sorted(memories)}"))


def _sensitivity_issues(path: Path, agg: Path) -> tuple[list[str], set[int]]:
    """Every arm present, at the main campaign's seed count, with finite summaries."""
    rows = _read_csv(path)
    by_arm, n_campaign = {row["arm"]: row for row in rows}, _campaign_seeds(agg)
    issues = _flags((set(by_arm) != set(SENSITIVITY_ARMS),
                     f"sensitivity arms expected={sorted(SENSITIVITY_ARMS)} got={sorted(by_arm)}"))
    for arm in sorted(SENSITIVITY_ARMS):
        row = by_arm.get(arm, {})
        n = int(row.get("n_seeds", 0))
        issues += _flags((n != n_campaign, f"{arm} seed count expected={n_campaign} got={n}"))
        issues += [f"{arm} missing finite {f}" for f in FINITE_SUMMARY if not _finite(row.get(f, "nan"))]
    return issues, set(range(max((int(r["n_seeds"]) for r in rows), default=0)))


def _tradeoff_issues(path: Path) -> tuple[list[str], set[int]]:
    """The full multiplier grid, every arm on one shared seed set of at least two seeds."""
    rows, arms, issues = _read_csv(path), {}, []
    for row in rows:
        label = f"{row['method']}/{row['scale']}"
        arms.setdefault(row["method"], set()).add(float(row["scale"]))
        issues += _flags((int(row["n"]) != len(row["seeds"].split()), f"{label} seed count mismatch"))
        issues += [f"{label} missing finite {m}_{s}" for m, s in itertools.product(("bal", "acc_parity", "eo", "worst"), ("mean", "std"))
                   if not _finite(row[f"{m}_{s}"])]
    if arms != TRADEOFF_SCALES:
        issues.append(f"tradeoff grid expected={TRADEOFF_SCALES} got={arms}")
    seed_sets = {tuple(int(s) for s in row["seeds"].split()) for row in rows}
    if len(seed_sets) != 1 or len(next(iter(seed_sets))) < 2:
        return issues + [f"tradeoff seed sets inconsistent: sets={sorted(seed_sets)}"], set()
    return issues, set(next(iter(seed_sets)))


def _pilot_issues(paths: list[Path]) -> list[str]:
    """The conditional-surrogate pilot: one 20-trial study whose result supports its stop decision."""
    summary, trials, probe = map(_read_csv, paths)
    if len(summary) != 1:
        return [f"conditional pilot summary rows={len(summary)}"]
    row, complete = summary[0], sum(t["state"] == "COMPLETE" for t in trials)
    return _flags(
        (row["study"] != "Fair-DER++_v6-bios-bert_cond", "conditional pilot study name mismatch"),
        (row["mode"] != "conditional" or int(row["trials"]) != 20, "conditional pilot mode or trial budget mismatch"),
        (not float(row["best_val_score"]) < float(row["reference_unconditional_score"])
         or not row["decision"].startswith("do not proceed"), "conditional pilot result contradicts its stop decision"),
        (len(trials) != 20 or complete != 20, f"conditional trial ledger expected=20 complete got={complete}/{len(trials)}"),
        ({r["mode"] for r in probe} != {"unconditional", "conditional"},
         "conditional EO probe must contain both surrogate modes"),
        *((not math.isclose(float(r["composite"]), float(r["bal"]) - EO_PENALTY * float(r["acc_parity"]), abs_tol=1e-10),
           f"{r['mode']} EO-probe composite is inconsistent") for r in probe))


def _reference_issues(path: Path, agg: Path) -> list[str]:
    """The FSW fixed reference: one row at alpha=0.002, lambda=0.5, tau=2 with finite summaries."""
    rows = _read_csv(path)
    if len(rows) != 1:
        return [f"FSW reference summary rows={len(rows)}"]
    row, n_campaign = rows[0], _campaign_seeds(agg)
    return (_flags(*((not math.isclose(float(row[k]), v), f"FSW reference {k} mismatch")
                     for k, v in {"alpha": 0.002, "lambda": 0.5, "tau": 2.0}.items()),
                   (int(row["n_seeds"]) != n_campaign, f"FSW reference seed count expected={n_campaign} got={row['n_seeds']}"))
            + [f"FSW reference missing finite {f}" for f in FINITE_SUMMARY if not _finite(row[f])])


def _seed_diagnostic_issues(seed: int, seed_rows: list[dict], table: str) -> list[str]:
    """One seed's head-free rows hold both studies for every method; its mechanism rows cover OURS."""
    if "mechanism" in table:
        missing = OURS - {row["method"] for row in seed_rows}
        return _flags((missing, f"seed {seed} missing mechanism methods={sorted(missing)}"))
    studies = {row["study"] for row in seed_rows}
    by_study = lambda s: {row["method"] for row in seed_rows if row["study"] == s}
    return _flags((studies != {"ncm", "leakage"}, f"seed {seed} diagnostic studies={sorted(studies)}"),
                  (by_study("ncm") != BENCHMARK_METHODS["bios"], f"seed {seed} NCM method set incomplete"),
                  (by_study("leakage") != BENCHMARK_METHODS["bios"] | {"frozen_bert_input"},
                   f"seed {seed} leakage method set incomplete"))


def _diagnostic_issues(path: Path, agg: Path, benchmark: str, table: str,
                       expected_seeds: set[int] | None) -> tuple[list[str], set[int]]:
    """Per-seed diagnostics checked over the expected seeds (for mechanism rows, default: the campaign's)."""
    rows = [row for row in _read_csv(path) if row["benchmark"] == benchmark]
    present = {int(row["seed"]) for row in rows}
    if expected_seeds is None and "mechanism" in table:
        expected_seeds = set(range(_campaign_seeds(agg)))
    issues = [i for seed in sorted(expected_seeds or present)
              for i in _seed_diagnostic_issues(seed, [r for r in rows if r["seed"] == str(seed)], table)]
    return issues, present


def _runtime_issues(path: Path, benchmark: str) -> tuple[list[str], set[int]]:
    """Every method's wall time on one seed set, with FAIR-GEM and Fair-DER++ overhead ratios."""
    rows = _read_csv(path)
    by_method = {row["method"]: row for row in rows}
    seed_sets = {tuple(sorted(int(s) for s in row["seeds"].split())) for row in rows}
    refs = {"fair_gem": "agem", "fair_derpp": "derpp" if benchmark == "bios" else "der_pp"}
    issues = _flags((set(by_method) != BENCHMARK_METHODS[benchmark], "runtime method set incomplete"),
                    (len(seed_sets) != 1, "runtime rows do not share one seed set"),
                    *((by_method.get(m, {}).get("reference") != ref or not by_method.get(m, {}).get("overhead_ratio_mean"),
                       f"{m} runtime overhead ratio missing") for m, ref in refs.items()))
    return issues, set(next(iter(seed_sets))) if len(seed_sets) == 1 else set()


def _method_set_issues(path: Path, expected: set[str], table: str) -> list[str]:
    """Ablation files may hold extra variants; every other file holds exactly the expected methods."""
    methods = ({str(m) for m in np.load(path, allow_pickle=True)["methods"]} if path.suffix == ".npz"
               else {row.get("method") for row in _read_csv(path)})
    if missing := expected - methods:
        return [f"{path.name} missing methods={sorted(missing)}"]
    return _flags(("ablation" not in table and methods != expected,
                   f"{path.name} method set expected={sorted(expected)} got={sorted(methods)}"))


def _final_row_view_issues(view_path: Path) -> list[str]:
    """Whether the Spurious final-row view is exactly results_agg.npz's final row and NaN elsewhere."""
    source_path = view_path.parent / "results_agg.npz"
    if not source_path.exists():
        return ["results_agg.npz source missing for final-row view"]
    source, view = np.load(source_path, allow_pickle=True), np.load(view_path, allow_pickle=True)
    issues = _flags((not np.array_equal(source["seeds"], view["seeds"]), "final-row view seed list differs from results_agg.npz"))
    for key in (k for k, _ in METRICS["spurious"].values() if k not in BWT_KEYS and k in source.files):
        for method in METHODS["spurious"]:
            s = np.asarray(source[key].item()[method], dtype=float)  # [T, T]
            v = np.asarray(view[key].item()[method], dtype=float)  # [T, T]
            issues += _flags((not np.allclose(s[-1], v[-1], equal_nan=True), f"final-row view differs for {key}/{method}"),
                             (np.isfinite(v[:-1]).any(), f"final-row view contains non-final data for {key}/{method}"))
    return issues


def _aggregate_issues(paths: list[Path], benchmark: str, table: str) -> tuple[list[str], set[int]]:
    """Cross-seed aggregates: the right method set, and the seeds the first .npz records."""
    expected = ABLATION_VARIANTS if "ablation" in table else BENCHMARK_METHODS[benchmark]
    issues = [i for path in paths for i in _method_set_issues(path, expected, table)]
    if benchmark == "spurious" and "final-row view" in table:
        issues += _final_row_view_issues(paths[0])
    data = np.load(paths[0], allow_pickle=True)  # every aggregate table lists its .npz first
    return issues, {int(s) for s in data["seeds"]}


def _kind_checks(spec: dict, paths: list[Path], agg: Path, benchmark: str,
                 expected_seeds: set[int] | None) -> tuple[list[str], set[int], str]:
    """(issues, seeds, seed_note) from the checker for this table's kind; every artifact exists."""
    kind, first = spec.get("kind", "aggregate"), paths[0]
    issues, seeds = {
        "aggregate": lambda: _aggregate_issues(paths, benchmark, spec["table"]),
        "pilot": lambda: (_pilot_issues(paths), set()),
        "tuning": lambda: (_tuning_issues(first, benchmark), set()),
        "sensitivity": lambda: _sensitivity_issues(first, agg),
        "tradeoff": lambda: _tradeoff_issues(first),
        "reference": lambda: (_reference_issues(first, agg), set(range(5))),
        "diagnostic": lambda: _diagnostic_issues(first, agg, benchmark, spec["table"], expected_seeds),
        "runtime": lambda: _runtime_issues(first, benchmark),
    }[kind]()
    return issues, seeds, SEED_NOTES[kind]


def _table_row(root: Path, spec: dict, expected_seeds: set[int] | None) -> dict:
    benchmark = spec["benchmark"]
    agg = _code_dir(root, benchmark, "aggregates")
    base = (root / AUDIT.relative_to(ROOT) if spec.get("scope") == "results"
            else _code_dir(root, benchmark, spec.get("scope", "aggregates")))
    paths = [base / name for name in spec["files"]]
    if all(p.exists() for p in paths):
        issues, seeds, seed_note = _kind_checks(spec, paths, agg, benchmark, expected_seeds)
    else:
        issues, seeds, seed_note = ["required artifact missing"], set(), ""
    if (expected_seeds is not None and spec.get("kind") not in {"tuning", "sensitivity", "pilot", "reference"}
            and seeds != expected_seeds):
        issues.append(f"seed mismatch expected={sorted(expected_seeds)} got={sorted(seeds)}")
    return {"benchmark": benchmark, "table": spec["table"], "protocol": spec["protocol"],
            "source_script": spec["source_script"],
            "result_files": "; ".join(f"{n}:{'present' if p.exists() else 'missing'}"
                                      for n, p in zip(spec["files"], paths)),
            "metrics": spec["metrics"], "n_seeds": len(seeds) if seeds else "", "seed_note": seed_note,
            "status": "incomplete" if issues else "ready", "issues": "; ".join(issues)}


def write_table_audit(root: Path, benchmarks: set[str], expected_seeds: set[int] | None) -> tuple[Path, list[dict]]:
    rows = [_table_row(root, spec, expected_seeds) for spec in TABLES if spec["benchmark"] in benchmarks]
    return _write_audit(root, "table_audit.csv", rows, benchmarks, [
        "benchmark", "table", "protocol", "source_script", "result_files", "metrics", "n_seeds", "seed_note",
        "status", "issues"]), rows


# ---- mechanism_diagnostics.csv and probe_diagnostics.csv ----

def _run_sources(code: Path, expected_seeds: set[int] | None, filename: str) -> list[tuple[int, Path]]:
    """(seed, runs/seed<N>/filename) for the expected seeds, or for every seed that has the file."""
    seeds = (sorted(expected_seeds) if expected_seeds is not None
             else sorted(int(p.parent.name.removeprefix("seed")) for p in (code / "runs").glob(f"seed*/{filename}")))
    return [(seed, code / "runs" / f"seed{seed}" / filename) for seed in seeds]


def _alignment_values(result_path: Path, benchmark: str, task_idx: int) -> dict[str, str]:
    """final_<method>_<metric>: our methods' final-model score on task `task_idx`."""
    data = np.load(result_path, allow_pickle=True)
    t_final = len(data["states"]) - 1
    return {f"final_{method}_{label}": _fmt(values[method][t_final, task_idx])
            for label, (key, _) in METRICS[benchmark].items()
            if key not in BWT_KEYS and key in data.files
            for values in [data[key].item()]
            for method in sorted(OURS & values.keys()) if task_idx < values[method].shape[1]}


def _seed_mechanism_rows(benchmark: str, seed: int, path: Path) -> list[dict]:
    """One seed's projection diagnostics, a row per method and task, with final metrics."""
    result_path = path.parent / "results_test.npz"
    return [{"benchmark": benchmark, "seed": seed, "method": method, "task": task_idx,
             **{key: _fmt(value) for key, value in sorted(by_task[task_idx].items())},
             **_alignment_values(result_path, benchmark, int(task_idx))}
            for method, by_task in np.load(path, allow_pickle=True).item().items()
            for task_idx in sorted(by_task)]


def _benchmark_mechanism_rows(root: Path, benchmark: str, existing: list[dict],
                              expected_seeds: set[int] | None) -> list[dict]:
    """Rows rebuilt from the per-seed arrays, or the committed rows if rebuilding would blank a filled column."""
    committed = [row for row in existing if row.get("benchmark") == benchmark]
    sources = [(s, p) for s, p in _run_sources(_code_dir(root, benchmark), expected_seeds,
                                               "results_proj_stats.npy") if p.exists()]
    if not sources:
        return committed
    filled = {key for row in committed for key, value in row.items() if value not in ("", None)}
    available = {key for _, path in sources for by_task in np.load(path, allow_pickle=True).item().values()
                 for per_task in by_task.values() for key in per_task}
    lost = {k for k in filled - available if k not in {"benchmark", "seed", "method", "task"}
            and not k.startswith("final_")}
    if lost:
        print(f"  {benchmark}: per-seed diagnostics lack {sorted(lost)}; "
              f"keeping the committed rows rather than blanking them")
        return committed
    return [row for seed, path in sources for row in _seed_mechanism_rows(benchmark, seed, path)]


def write_mechanism_diagnostics(root: Path, benchmarks: set[str], expected_seeds: set[int] | None) -> Path:
    existing = _read_csv(root / AUDIT.relative_to(ROOT) / "mechanism_diagnostics.csv")
    rows = [row for benchmark in BENCH_ORDER if benchmark in benchmarks
            for row in _benchmark_mechanism_rows(root, benchmark, existing, expected_seeds)]
    return _write_audit(root, "mechanism_diagnostics.csv", rows, benchmarks, list(existing[0]) if existing else [])


def _ncm_rows(seed: int, path: Path) -> list[dict]:
    """One seed's NCM readout, a row per method and metric (final-row mean)."""
    ncm = np.load(path, allow_pickle=True)
    return [{"benchmark": "bios", "seed": seed, "study": "ncm", "method": method, "metric": label,
             "mean": _fmt(_final_mean(matrix))}
            for label, (key, _) in METRICS["bios"].items() if key in ncm.files
            for method, matrix in ncm[key].item().items()]


def _leakage_rows(seed: int, path: Path) -> list[dict]:
    """One seed's gender-leakage probe, a row per representation and metric (task mean)."""
    leakage = np.load(path, allow_pickle=True).item()
    groups = {"frozen_bert_input": leakage.get("baseline", {}), **leakage.get("methods", {})}
    return [{"benchmark": "bios", "seed": seed, "study": "leakage", "method": method, "metric": metric,
             "mean": _fmt(np.mean(values))}
            for (method, by_task), metric in itertools.product(groups.items(), ("acc", "auc"))
            if (values := [v[metric] for v in by_task.values() if metric in v])]


def write_probe_diagnostics(root: Path, benchmarks: set[str], expected_seeds: set[int] | None) -> Path:
    rows = []
    if "bios" in benchmarks:
        code = _code_dir(root, "bios")
        rows += [r for seed, p in _run_sources(code, expected_seeds, "results_ncm_full.npz") if p.exists()
                 for r in _ncm_rows(seed, p)]
        rows += [r for seed, p in _run_sources(code, expected_seeds, "results_leakage.npy") if p.exists()
                 for r in _leakage_rows(seed, p)]
    return _write_audit(root, "probe_diagnostics.csv", rows, benchmarks,
                        ["benchmark", "seed", "study", "method", "metric", "mean"])


# ---- writing ----

def _write_audit(root: Path, name: str, rows: list[dict], benchmarks: set[str], fieldnames: list[str]) -> Path:
    """results/audit/<name>: the new rows plus the file's rows for benchmarks not audited now, in benchmark
    order; columns are the given fields, then any other key in first-seen order."""
    path = root / AUDIT.relative_to(ROOT) / name
    rows = sorted([r for r in _read_csv(path) if r["benchmark"] not in benchmarks] + rows,
                  key=lambda r: BENCH_ORDER[r["benchmark"]])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(csv_text(rows, list(dict.fromkeys([*fieldnames, *(k for r in rows for k in r)]))).encode())
    return path


def _strict_failures(table_rows: list[dict], benchmarks: set[str]) -> int:
    incomplete = [r for r in table_rows if r["benchmark"] in benchmarks and r["status"] != "ready"]
    if incomplete:
        print("STRICT AUDIT FAILED:")
        for row in incomplete:
            print(f"  {row['benchmark']} / {row['table']}: {row['issues']}")
    return int(bool(incomplete))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Audit result artifacts and claims.")
    parser.add_argument("--benchmark", choices=["all", "spurious", "bios"], default="all")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    parser.add_argument("--expected-seeds", nargs="+", type=int,
                        help="Require artifacts and diagnostics from exactly these seeds.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any selected table is incomplete.")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    benchmarks = set(BENCH_ORDER) if args.benchmark == "all" else {args.benchmark}
    expected_seeds = set(args.expected_seeds) if args.expected_seeds else None
    if args.strict and expected_seeds is None:
        raise SystemExit("--strict requires --expected-seeds")
    if args.strict and len(expected_seeds) < 3:
        raise SystemExit("--strict requires at least three distinct seeds")

    mechanism = write_mechanism_diagnostics(root, benchmarks, expected_seeds)
    probes = write_probe_diagnostics(root, benchmarks, expected_seeds)
    claims = write_claim_check(root, benchmarks)
    table, table_rows = write_table_audit(root, benchmarks, expected_seeds)
    for path in (table, claims, mechanism, probes):
        print(f"Wrote {path.relative_to(root)}")
    return _strict_failures(table_rows, benchmarks) if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
