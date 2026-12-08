"""Every Spurious sub-study: its command, artifact and seed-count column, held to the main campaign's seed count.

    python evaluation/substudies.py [--check] | --run surrogate sensitivity | --run all
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import read_csv
from clea.paths import ROOT, SPURIOUS_AGG, SPURIOUS_DIAG

MAIN = SPURIOUS_AGG / "results_summary.csv"
PY = sys.executable


@dataclass
class Study:
    name: str
    artifact: Path
    seed_col: str | None  # None: the artifact has no seed column, so it is derived and not held to the campaign
    cmd: list[str] | None  # None: no runner here (norm's seed list is built at run time in build_cmd)


STUDIES = [
    Study("surrogate", SPURIOUS_DIAG / "surrogate_alignment.csv", None,
          [PY, str(ROOT / "evaluation/surrogate_alignment.py"), "--code-dir", str(ROOT / "clea" / "spurious")]),
    Study("sensitivity", SPURIOUS_DIAG / "sensitivity_summary.csv", "n_seeds",
          [PY, str(ROOT / "evaluation/emit_sensitivity_summary.py")]),
    Study("fsw_runtime", SPURIOUS_DIAG / "fsw_runtime_audit.csv", None,
          [PY, str(ROOT / "evaluation/fsw_runtime_audit.py"), "--benchmark", "spurious"]),
    Study("norm", SPURIOUS_DIAG / "norm_study.csv", "n_seeds", None),
    Study("fsw_reference", SPURIOUS_DIAG / "fsw_reference_summary.csv", "n_seeds",
          [PY, str(ROOT / "evaluation/fsw_reference.py")]),
    Study("environment", SPURIOUS_DIAG / "environment_sensitivity.csv", None, None),
]


def main_seeds() -> int:
    return int(read_csv(MAIN)[0]["n_seeds"])


def build_cmd(s: Study) -> list[str] | None:
    if s.name == "norm":
        return [PY, str(ROOT / "evaluation/norm_study.py"), "--code-dir", str(ROOT / "clea" / "spurious"),
                "--python", PY, "--seeds", *map(str, range(main_seeds()))]
    return s.cmd


def artifact_seeds(s: Study) -> str:
    if not s.artifact.exists():
        return "MISSING"
    if s.seed_col is None:
        return "n/a"
    vals = sorted({r[s.seed_col] for r in read_csv(s.artifact) if r.get(s.seed_col)})
    return ",".join(vals) or "?"


def status() -> int:
    """Print each sub-study's seed count against the campaign; returns how many are missing or stale."""
    n = main_seeds()
    print(f"main campaign: {n} seeds ({MAIN.relative_to(ROOT)})\n")
    print(f"{'study':14s} {'seeds':>8s}  {'state':10s} {'artifact'}")
    bad = 0
    for s in STUDIES:
        got = artifact_seeds(s)
        state = {"n/a": "derived", "MISSING": "MISSING", str(n): "ok"}.get(got, "STALE")
        bad += state in ("MISSING", "STALE")
        print(f"{s.name:14s} {got:>8s}  {state:10s} {s.artifact.name}")
    return bad


def run(names: list[str]) -> int:
    """Run the named sub-studies (or all); returns how many failed."""
    failed = 0
    for s in (s for s in STUDIES if s.name in names or "all" in names):
        cmd = build_cmd(s)
        if cmd is None:
            print(f"[{s.name}] no runner declared -- regenerate it by hand")
            continue
        print(f"[{s.name}] {' '.join(cmd[:3])} ...")
        if (code := subprocess.run(cmd, cwd=ROOT).returncode):
            print(f"[{s.name}] FAILED (exit {code})")
            failed += 1
    return failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Exit 1 if any sub-study is missing or stale.")
    ap.add_argument("--run", nargs="*", metavar="STUDY", choices=[s.name for s in STUDIES] + ["all"])
    a = ap.parse_args()
    if a.run is not None:
        return run(a.run or ["all"])
    bad = status()
    if not a.check:
        return 0
    if bad:
        print(f"\n{bad} sub-study artifact(s) missing or behind the main campaign.")
        return 1
    print("\nall sub-studies agree with the main campaign.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
