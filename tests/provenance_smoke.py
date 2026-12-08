#!/usr/bin/env python3
"""Released numbers regenerate bit for bit from tracked runs/seed*/: aggregates, summaries (mean and sample
sd of per-seed final-row means, one seed budget per benchmark) and audit CSVs; audit --strict notices a
missing artifact, and compare_runs.py fails on every drift but wall-clock runtime."""
import csv
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation import compare_runs  # noqa: E402
from clea.paths import AUDIT, BIOS, BIOS_AGG, BIOS_RUNS, SPURIOUS, SPURIOUS_AGG, SPURIOUS_RUNS  # noqa: E402

SEEDS = [str(s) for s in range(10)]
SPURIOUS_COLS = {"BalAcc": "bal_acc", "AccParity": "eo", "EO": "eo_true", "TopRate": "dp", "WorstGroup": "worst_group"}
DRIFT = {  # kind: (edit to one run's contents, whether compare_runs must fail)
    "value": (lambda r: r["bal_acc"]["der_pp"].__setitem__((1, 0), 0.41), True),
    "nan_vs_value": (lambda r: r["bal_acc"]["der_pp"].__setitem__((0, 1), 0.7), True),
    "missing_method": (lambda r: r["bal_acc"].pop("fair_gem"), True),
    "dtype": (lambda r: r["bal_acc"].__setitem__("fair_gem", np.eye(2, dtype=np.float32)), True),
    "one_sided_key": (lambda r: r.__setitem__("extra", np.zeros(1)), True),
    "nested_group": (lambda r: r["groups"]["der_pp"].__setitem__("0", [0.5, 0.61]), True),
    "csv_byte": (lambda r: r.__setitem__("csv", "budget,eo\n0,0.11\n"), True),
    "missing_file": (lambda r: r.__setitem__("csv", None), True),
    "runtime_only": (lambda r: r.__setitem__("runtime", {"der_pp": np.array([9.0, 9.0])}), False),
}


def write_run(d: Path, edit=lambda r: None) -> Path:
    r = {"bal_acc": {"der_pp": np.array([[0.5, np.nan], [0.4, 0.6]]), "fair_gem": np.eye(2)},
         "runtime": {"der_pp": np.array([1.0, 2.0])}, "groups": {"der_pp": {"0": [0.5, 0.6]}},
         "csv": "budget,eo\n0,0.10\n"}
    edit(r)
    d.mkdir(parents=True)
    np.save(d / "results_groups.npy", r.pop("groups"), allow_pickle=True)
    if (csv_text := r.pop("csv")) is not None:
        (d / "ttbudget.csv").write_text(csv_text)
    np.savez(d / "results.npz", methods=np.array(["der_pp", "fair_gem"]), **r)
    return d


def compare_runs_failures(tmp: Path) -> list[str]:
    status = lambda a, b: run("evaluation/compare_runs.py", str(a), str(b), cwd=ROOT).returncode
    ref = write_run(tmp / "ref")
    failures = [] if status(ref, ref) == 0 else ["compare_runs: identical runs did not pass"]
    return failures + [f"compare_runs {kind}: exit {got}, expected {int(fails)}" for kind, (edit, fails) in DRIFT.items()
                       if (got := status(ref, write_run(tmp / kind, edit))) != int(fails)]


def run(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)


def regenerated(suite: str, flags: list[str], names: list[str], tmp: Path) -> list[str]:
    """Each named output that differs when aggregate.py reruns in a copy of the tree with its tracked runs/."""
    (runs, agg), work = {"spurious": (SPURIOUS_RUNS, SPURIOUS_AGG), "bios": (BIOS_RUNS, BIOS_AGG)}[suite], tmp / suite
    for src in (runs, ROOT / "clea", ROOT / "evaluation" / suite):
        shutil.copytree(src, work / src.relative_to(ROOT), ignore=shutil.ignore_patterns("__pycache__"))
    (work / agg.relative_to(ROOT)).mkdir(parents=True, exist_ok=True)
    if run(f"evaluation/{suite}/aggregate.py", *flags, "--seeds", *SEEDS, cwd=work).returncode:
        return [f"{suite}: aggregate.py {' '.join(flags)} failed"]
    return [f"{suite}/{n}: {d}" for n in names
            for d in compare_runs.compare_files(agg / n, work / agg.relative_to(ROOT) / n)]


def summary_mismatches(agg: str, summary: str) -> list[str]:
    """Spurious summary cells that are not the mean and sample sd over seeds of the final-row mean."""
    data, out = np.load(SPURIOUS_AGG / agg, allow_pickle=True), []
    for row in csv.DictReader((SPURIOUS_AGG / summary).open()):
        for col, key in ((c, k) for c, k in SPURIOUS_COLS.items()
                         if f"{c}_mean" in row and f"{k}__{row['method']}__per_seed" in data.files):
            per_seed = np.nanmean(data[f"{key}__{row['method']}__per_seed"][:, -1, :], axis=1)
            want = (np.mean(per_seed), np.std(per_seed, ddof=1), len(per_seed))
            got = (float(row[f"{col}_mean"]), float(row[f"{col}_std"]), int(row["n_seeds"]))
            out += [] if np.allclose(want[:2], got[:2], rtol=0, atol=6e-5) and want[2] == got[2] \
                else [f"{summary} {row['method']}/{col}: {got} vs per-seed {want}"]
    return out


def seed_budgets() -> list[str]:
    """A line for each benchmark whose released summaries disagree on the seed count."""
    counts = {code.parent.name: {f.name: {r["n_seeds"] for r in csv.DictReader(f.open())}
                                 for f in sorted(code.glob("results*summary.csv"))} for code in (SPURIOUS_AGG, BIOS_AGG)}
    return [f"{bench}: seed budgets differ: {c}" for bench, c in counts.items() if len(set().union(*c.values())) != 1]


def audit_failures(tmp: Path) -> list[str]:
    """audit_results.py writes the tracked audit CSVs, and --strict notices a missing artifact."""
    root, audit = tmp / "audit", tmp / "audit" / AUDIT.relative_to(ROOT)
    for suite in (SPURIOUS, BIOS):
        (root / suite.relative_to(ROOT)).parent.mkdir(parents=True, exist_ok=True)
        (root / suite.relative_to(ROOT)).symlink_to(suite)
    shutil.copytree(AUDIT, audit, dirs_exist_ok=True)
    run("evaluation/audit_results.py", "--root", str(root), "--expected-seeds", *SEEDS, cwd=ROOT)
    out = [f"{f.relative_to(ROOT)} is not what audit_results.py writes"
           for f in sorted(AUDIT.glob("*.csv"))
           if not filecmp.cmp(f, audit / f.name, shallow=False)]
    (root / SPURIOUS.relative_to(ROOT)).unlink()
    shutil.copytree(SPURIOUS, root / SPURIOUS.relative_to(ROOT),
                    ignore=lambda d, names: ["results_agg.npz"] if Path(d) == SPURIOUS_AGG else [])
    strict = run("evaluation/audit_results.py", "--root", str(root), "--benchmark", "spurious",
                 "--expected-seeds", *SEEDS, "--strict", cwd=ROOT)
    if strict.returncode == 0 or "required artifact missing" not in strict.stdout:
        out.append("audit_results.py --strict passed with results_agg.npz removed")
    return out


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        bios_names = sorted(p.name for p in [*BIOS_AGG.glob("results*_agg.npz"),
                                             *BIOS_AGG.glob("results*_summary.csv")]) + ["runtime_summary.csv"]
        failures = regenerated("bios", ["--all"], bios_names, Path(tmp))
        failures += regenerated("spurious", ["--tradeoff"], ["tradeoff_curves_agg.csv"], Path(tmp))
        failures += audit_failures(Path(tmp)) + compare_runs_failures(Path(tmp) / "drift")
    for agg, summary in (("results_agg.npz", "results_summary.csv"),
                         ("results_test_agg.npz", "results_test_summary.csv"),
                         ("results_ablations_agg.npz", "results_ablations_summary.csv")):
        failures += summary_mismatches(agg, summary)
    failures += seed_budgets()
    print("\n".join(failures) or "PASS: released numbers regenerate from tracked per-seed data")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
