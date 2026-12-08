#!/usr/bin/env python3
"""bios_controls.py on the released per-seed arrays reproduces the released EO and balanced accuracy, a
textbook t-interval and home-free receipts, refuses to overwrite, and passes --check after writing."""
import contextlib
import csv
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]
from clea.paths import BIOS_AGG  # noqa: E402
import bios_controls as bc  # noqa: E402
import no_retraining as nr  # noqa: E402


def e4_failures() -> list[str]:
    e4 = dict(re.findall(r"\\newcommand\{\\(Mon\w+)\}\{([^}]*)\}", (ROOT / "paper/studies.tex").read_text()))
    seeds, traj = nr.spurious_trajectories()
    failures = [] if e4["MonSeeds"] == str(len(seeds)) else [f"E4 used {e4['MonSeeds']} seeds, not {len(seeds)}"]
    for method, tag in (("der_pp", "Derpp"), ("fair_derpp", "Fairderpp"), ("fsw", "Fsw"),
                        ("fair_gem", "Fairgem"), ("agem", "Agem")):
        o = nr.alarm_outcomes(nr.retention_drop(traj[method]["bal_acc"]), nr.past_mean(traj[method]["ap"]), *nr.HEADLINE)
        got = {"AccSilent": str(o["n_seeds"] - o["utility_only"] - o["both"]),
               "GapFired": str(o["disparity_only"] + o["both"]),
               "GapTask": f"{o['mean_first_disparity']:.1f}".removesuffix(".0")}
        failures += [f"{method} {k}: no_retraining {v}, E4 {e4[f'Mon{tag}{k}']}"
                     for k, v in got.items() if f"Mon{tag}{k}" in e4 and v != e4[f"Mon{tag}{k}"]]
    return failures


def bios_controls_failures(tmp: Path) -> list[str]:
    d = np.array([0.01, -0.004, 0.012, 0.003, 0.0, 0.007, -0.002, 0.009, 0.004, 0.006])
    got, half = bc.intervals(d), stats.t.ppf(0.975, 9) * d.std(ddof=1) / np.sqrt(10)
    failures = [] if np.isclose(got["t_lo"], d.mean() - half) and got["boot_hi"] - got["boot_lo"] < 2 * half \
        else [f"interval mismatch: {got}"]
    bc.OUT, src = tmp / "controls", tmp / "synced"
    for s, name in ((s, n) for s in bc.SEEDS for n in bc.required("tok128")):
        (src / "runs" / f"seed{s}").mkdir(parents=True, exist_ok=True)
        shutil.copy2(bc.RELEASED / f"seed{s}" / name, src / "runs" / f"seed{s}" / name)
    (src / "receipts").mkdir()
    receipt = {"command": f"{Path.home()}/x/python eval_all.sh", "shard": 0, "exit_code": 0, "commit": bc.STUDIES["tok128"]["commit"],
               "knobs": bc.KNOBS["tok128"], "seeds": [str(s) for s in bc.SEEDS]}
    (src / "receipts" / "shard0.json").write_text(json.dumps(receipt))
    failures += [] if all(bc.receipt_problems("tok128", [{**receipt, **bad}]) for bad in (
        {"exit_code": 1}, {"knobs": {}}, {"seeds": ["0"]})) else ["a failed, mis-knobbed or partial run's receipt passed"]
    bc.import_study("tok128", src)
    bc.write("tok128")
    table = bc.per_seed_table("tok128")
    released = {r["method"]: r for r in csv.DictReader((BIOS_AGG / "results_test_summary.csv").open())}
    failures += [f"{m} {label}: {got} vs released {released[m][f'{label}_mean']}"
                 for m in bc.STUDIES["tok128"]["methods"] for label in ("EO", "BalAcc")
                 if (got := f"{np.mean([table[(s, m)][label] for s in bc.SEEDS]):.4f}") != released[m][f"{label}_mean"]]
    kept = (bc.OUT / "tok128" / "receipts" / "shard0.json").read_text()
    failures += [] if str(Path.home()) not in kept and "~/x/python" in kept else ["receipt kept the home directory"]
    for step in (lambda: bc.import_study("tok128", src), lambda: bc.write("tok128")):
        with contextlib.suppress(SystemExit):
            step()
            failures.append("an existing result was overwritten")
    return failures + ([] if bc.check() == 0 else ["--check is not clean right after a write"])


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        failures = e4_failures() + bios_controls_failures(Path(tmp))
    print("\n".join(failures) or "PASS: the control-study tools reproduce study E4 and the released Bias in Bios table")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
