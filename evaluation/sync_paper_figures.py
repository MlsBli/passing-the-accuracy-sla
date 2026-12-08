#!/usr/bin/env python3
"""Copy generated figures into the collision-free paper package."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import BIOS_FIGURES, PAPER_FIGURES, ROOT, SPURIOUS_FIGURES

SP, BI = (d.relative_to(ROOT).as_posix() for d in (SPURIOUS_FIGURES, BIOS_FIGURES))

FIGURES = {
    f"{SP}/motivation.pdf": "spurious_motivation.pdf",
    f"{SP}/summary_main.pdf": "spurious_summary_main.pdf",
    f"{SP}/tradeoff_strength.pdf": "spurious_tradeoff_strength.pdf",
    f"{SP}/eo_dp_trajectory.pdf": "spurious_trajectories.pdf",
    f"{SP}/forgetting_heatmaps.pdf": "spurious_forgetting_heatmaps.pdf",
    f"{SP}/ablations/ablations_fair_gem.pdf": "spurious_ablation_fair_gem.pdf",
    f"{SP}/ablations/ablations_fair_derpp.pdf": "spurious_ablation_fair_derpp.pdf",
    f"{SP}/norm_study.pdf": "spurious_normalization.pdf",
    f"{SP}/surrogate_alignment.pdf": "spurious_surrogate_alignment.pdf",
    f"{BI}/head_vs_probe.pdf": "bios_head_vs_probe.pdf",
    f"{BI}/pareto_frontier_test.pdf": "bios_pareto_head.pdf",
    f"{BI}/summary_comparison_retune.pdf": "bios_probe_summary.pdf",
    f"{BI}/ncm_comparison.pdf": "bios_ncm.pdf",
    f"{BI}/head_vs_probe_appendix.pdf": "bios_head_vs_probe_metrics.pdf",
    f"{BI}/projection_diagnostics.pdf": "bios_projection_diagnostics.pdf",
    f"{BI}/leakage.pdf": "bios_gender_leakage.pdf",
    f"{BI}/surrogate_alignment_nondegenerate.pdf": "bios_surrogate_alignment.pdf",
}

# Written straight into paper/figures/ by evaluation/plot_venue_figures.py rather
# than synced from a benchmark tree, because they are drawn from the tracked
# aggregates rather than produced by a training run. Listed so --check does not
# treat them as strays.
GENERATED_IN_PLACE = {
    "bios_collapse_artifact.pdf",
    "spurious_monitor_simulation.pdf",
    "bios_budget_recovery.pdf",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    """Copy the generated figures into paper/figures/, or with --check verify the copies."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that the packaged figures match their generated sources",
    )
    args = parser.parse_args()

    missing = [source for source in FIGURES if not (ROOT / source).is_file()]
    if missing:
        raise SystemExit("Missing generated figures:\n  " + "\n  ".join(missing))

    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    if not args.check:
        for source_name, target_name in FIGURES.items():
            shutil.copy2(ROOT / source_name, PAPER_FIGURES / target_name)
            print(f"{source_name} -> paper/figures/{target_name}")
        return 0

    stale = [target_name for source_name, target_name in FIGURES.items()
             if not (PAPER_FIGURES / target_name).is_file()
             or digest(ROOT / source_name) != digest(PAPER_FIGURES / target_name)]
    if stale:
        raise SystemExit("Stale paper figures:\n  " + "\n  ".join(stale))
    print(f"Paper figure package is current ({len(FIGURES)} generated figures).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
