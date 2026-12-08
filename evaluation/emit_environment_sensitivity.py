"""Method runtime in two environments, each normalized by its own DER++; FSW's LP time varies ~100x with SciPy's backend.

    python evaluation/emit_environment_sensitivity.py [--check]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_results import METHODS  # noqa: E402
from clea.outputs import check, check_flag, csv_text, read_csv, rel, write
from clea.paths import SPURIOUS_AGG, SPURIOUS_DIAG

OUT = SPURIOUS_DIAG / "environment_sensitivity.csv"
# A: the runtime table from the original campaign's machine; B: this checkout's.
ENV_A, ENV_B = SPURIOUS_DIAG / "runtime_reference_environment.csv", SPURIOUS_AGG / "runtime_summary.csv"


def read(path: Path) -> dict[str, float]:
    return {r["method"]: float(r["total_seconds_mean"]) for r in read_csv(path)}


def comparison(a: dict[str, float], b: dict[str, float]) -> list[dict]:
    """Per method: each environment's seconds, its ratio to that environment's DER++, and max/min ratio."""
    rows = []
    for m in METHODS["spurious"]:
        ra, rb = a[m] / a["der_pp"], b[m] / b["der_pp"]
        rows.append({"method": m, "env_a_seconds": f"{a[m]:.3f}", "env_b_seconds": f"{b[m]:.3f}",
                     "env_a_over_derpp": f"{ra:.4f}", "env_b_over_derpp": f"{rb:.4f}",
                     "ratio_of_ratios": f"{max(ra, rb) / max(min(ra, rb), 1e-12):.2f}"})
    return rows


def main() -> int:
    rows = comparison(read(ENV_A), read(ENV_B))
    if check_flag(__doc__.split("\n\n")[0]):
        return check({OUT: csv_text(rows)}, "python evaluation/emit_environment_sensitivity.py")
    write({OUT: csv_text(rows)}, overwrite=True)
    fsw = next(r for r in rows if r["method"] == "fsw")
    print(f"Wrote {rel(OUT)}; FSW = {fsw['env_a_over_derpp']}x DER++ in A, "
          f"{fsw['env_b_over_derpp']}x in B (spread {fsw['ratio_of_ratios']}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
