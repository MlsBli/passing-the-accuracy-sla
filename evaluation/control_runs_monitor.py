#!/usr/bin/env python3
"""Per-seed monitor outcomes for the Spurious control runs.

Writes results/controls/spurious_projection_penalty_drift/monitor.csv: whether no_retraining.py's alarms fire,
and gap growth mean_i F[T-1, i] - F[i, i].

    python evaluation/control_runs_monitor.py --root /abs/path
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import no_retraining as nr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import csv_text, rel, write
from clea.paths import SPURIOUS_CONTROLS

OUT = SPURIOUS_CONTROLS["projection_penalty_drift"] / "monitor.csv"


def job_rows(path: Path) -> list[dict]:
    study, cell, seed = path.parts[-3], path.parts[-2], int(path.stem[4:])
    d = np.load(path)
    rows = []
    for m in (str(x) for x in d["methods"]):
        acc, ap = d[f"bal_acc__{m}"][None], d[f"ap__{m}"][None]  # [1, T, T]
        drop, gap = nr.retention_drop(acc)[0], nr.past_mean(ap)[0]  # [T]
        T = ap.shape[1]
        growth = np.nanmean(ap[0, T - 1, : T - 1] - np.diagonal(ap[0])[: T - 1])
        rows.append({"study": study, "cell": cell, "method": m, "seed": seed,
                     "acc_alarm": int((drop < -nr.HEADLINE[0]).any()),
                     "gap_alarm": int((gap > nr.HEADLINE[1]).any()),
                     "gap_growth": f"{growth:.6f}"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    root = ap.parse_args().root.expanduser()
    paths = sorted(root.glob("*/*/seed*.npz"))
    assert len(paths) == 100, f"expected 100 finished jobs under {root}, found {len(paths)}"
    manifest = json.loads((OUT.parent / "manifest.json").read_text())
    assert {str(p.relative_to(root)) for p in paths} == set(manifest["inputs"]), "inputs differ from per_seed.csv's"
    rows = [r for p in paths for r in job_rows(p)]
    write({OUT: csv_text(rows)})
    print(f"Wrote {rel(OUT)} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
