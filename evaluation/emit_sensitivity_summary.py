"""sensitivity_summary.csv from the cycle, buffer and SGD arms of results_ablations_summary.csv.

    python evaluation/emit_sensitivity_summary.py [--check]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import check, check_flag, csv_text, read_csv, rel, write
from clea.paths import SPURIOUS_AGG, SPURIOUS_DIAG

SRC = SPURIOUS_AGG / "results_ablations_summary.csv"
OUT = SPURIOUS_DIAG / "sensitivity_summary.csv"
ARMS = sorted([*(f"fair_gem_cycles_{c}" for c in (1, 3, 5, 30)),
               *(f"{m}_mem{n}" for m in ("agem", "derpp", "fair_gem", "fair_derpp") for n in (200, 1600)),
               "fair_gem_sgd_proj", "fair_derpp_sgd_proj"])
FIELDS = ["arm", "n_seeds", "BalAcc_mean", "BalAcc_std", "AccParity_mean", "AccParity_std"]


def main() -> int:
    src = {r["method"]: r for r in read_csv(SRC)}
    text = csv_text([{"arm": a, "n_seeds": src[a]["n_seeds"], **{f: f"{float(src[a][f]):.4f}" for f in FIELDS[2:]}}
                     for a in ARMS], FIELDS)
    if check_flag(__doc__.split("\n\n")[0]):
        return check({OUT: text}, "python evaluation/emit_sensitivity_summary.py")
    write({OUT: text}, overwrite=True)
    print(f"Wrote {rel(OUT)} ({len(ARMS)} arms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
