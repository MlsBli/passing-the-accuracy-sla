#!/usr/bin/env python3
"""Summarize FSW overhead and sample-weight behavior from tracked artifacts."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import csv_text, read_csv, rel, write
from clea.paths import AUDIT, BIOS_AGG, BIOS_DIAG, SPURIOUS_AGG, SPURIOUS_DIAG

# benchmark -> (where runtime_summary.csv is read, where fsw_runtime_audit.csv is written)
DIRS = {"spurious": (SPURIOUS_AGG, SPURIOUS_DIAG), "bios": (BIOS_AGG, BIOS_DIAG)}
FIELDS = ["benchmark", "row_type", "seed", "task", "epochs", "total_samples", "kept_frac_mean", "kept_frac_min",
          "kept_frac_max", "kept_frac_last", "mean_w_s0", "mean_w_s1", "fsw_seconds_mean", "fsw_seconds_std",
          "reference_method", "reference_seconds_mean", "fsw_over_reference", "note"]


def _runtime_rows(benchmark: str) -> list[dict]:
    """FSW's mean wall time over every other method's."""
    by_method = {row["method"]: row for row in read_csv(DIRS[benchmark][0] / "runtime_summary.csv")}
    fsw = by_method.pop("fsw")
    fsw_sec = float(fsw["total_seconds_mean"])
    return [{"benchmark": benchmark, "row_type": "runtime_ratio", "fsw_seconds_mean": f"{fsw_sec:.3f}",
             "fsw_seconds_std": fsw["total_seconds_std"], "reference_method": method,
             "reference_seconds_mean": f"{ref:.3f}", "fsw_over_reference": f"{fsw_sec / ref:.3f}",
             "note": "wall-clock mean from runtime_summary.csv"}
            for method, row in by_method.items() for ref in [float(row["total_seconds_mean"])]]


def _weight_row(benchmark: str, row: dict) -> dict:
    """One FSW task's kept fraction and mean group weights over its per-epoch LP solves."""
    epochs = ast.literal_eval(row["weight_epochs"])
    kept = [e["kept"] / e["total"] for e in epochs]
    return {"benchmark": benchmark, "row_type": "weight_task", "seed": row["seed"], "task": row["task"],
            "epochs": len(epochs), "total_samples": epochs[-1]["total"], "kept_frac_mean": f"{mean(kept):.6f}",
            "kept_frac_min": f"{min(kept):.6f}", "kept_frac_max": f"{max(kept):.6f}",
            "kept_frac_last": f"{kept[-1]:.6f}", "mean_w_s0": f"{mean(e['mean_w_s0'] for e in epochs):.6f}",
            "mean_w_s1": f"{mean(e['mean_w_s1'] for e in epochs):.6f}",
            "note": "one LP weight solve per epoch; task 0 has no memory and is unweighted"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=sorted(DIRS), default="spurious")
    benchmark = parser.parse_args().benchmark
    rows = _runtime_rows(benchmark) + [  # weight_epochs is empty for unweighted tasks
        _weight_row(benchmark, r) for r in read_csv(AUDIT / "mechanism_diagnostics.csv")
        if r["benchmark"] == benchmark and r["method"] == "fsw" and r.get("weight_epochs")]
    out_path = DIRS[benchmark][1] / "fsw_runtime_audit.csv"
    write({out_path: csv_text(rows, FIELDS, "\r\n")}, overwrite=True)  # tracked as CRLF; substudies.py --run refreshes it
    print(f"Wrote {rel(out_path)} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
