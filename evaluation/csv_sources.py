#!/usr/bin/env python3
"""Every tracked CSV names its maker and command, in a csv_sources.json per directory (null maker: nothing here writes it).
--check fails on a CSV covered zero or two times, an orphan entry, a missing maker or a stale manifest. Stdlib only.

    python3 evaluation/csv_sources.py [--check]
"""
from __future__ import annotations

import fnmatch
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea import paths
from clea.outputs import SEEDS as RELEASED_SEEDS, check, check_flag, git, write

ROOT = paths.ROOT
NAME = "csv_sources.json"
BIOS, SPUR, FROZEN, RESULTS = (d.relative_to(ROOT).as_posix()
                               for d in (paths.BIOS, paths.SPURIOUS, paths.BIOS_FROZEN_AGG, paths.RESULTS))
SEEDS = " ".join(map(str, RELEASED_SEEDS))
RELEASE = "No script in this repository writes it; it entered with the release commit, dd3164a. "
BS, BA, SS, SA = "scripts/bios", "evaluation/bios", "scripts/spurious", "evaluation/spurious"


# Directory -> (pattern relative to it, maker relative to the root or None, command, note).
# RESULTS last: owner() takes the first match, so the suites' tables win.
SOURCES = {
    BIOS: [
        ("aggregates/results*_summary.csv", f"{BA}/aggregate.py", f"python {BA}/aggregate.py --all --seeds {SEEDS}", ""),
        ("aggregates/runtime_summary.csv", f"{BA}/aggregate.py", f"python {BA}/aggregate.py --all --seeds {SEEDS}", ""),
        ("runs/seed*/ttbudget.csv", f"{BS}/eval_ttbudget.py", f"python {BS}/eval_ttbudget.py --seed <N>", ""),
        ("aggregates/ttbudget_summary.csv", f"{BS}/eval_ttbudget.py", f"python {BS}/eval_ttbudget.py --aggregate --seeds {SEEDS}", ""),
        ("aggregates/tuning_summary.csv", f"{BS}/tune.py", f"python {BS}/tune.py --write-config",
         "The same run writes the selection into clea/bios/config.py."),
        ("diagnostics/pilot_eo_probe.csv", f"{BS}/pilot_eo_probe.py", f"python {BS}/pilot_eo_probe.py", ""),
        ("diagnostics/pilot_conditional_trials.csv", f"{BS}/pilot_eo_probe.py", f"python {BS}/pilot_eo_probe.py", ""),
        ("diagnostics/pilot_conditional.csv", None, "", RELEASE + "It summarizes the conditional-surrogate tuning pilot whose "
         "per-trial record is pilot_conditional_trials.csv."),
        ("diagnostics/fsw_runtime_audit.csv", "evaluation/fsw_runtime_audit.py", "python evaluation/fsw_runtime_audit.py --benchmark bios", ""),
        ("diagnostics/surrogate_alignment.csv", "evaluation/surrogate_alignment.py",
         "python evaluation/surrogate_alignment.py --code-dir clea/bios", ""),
        ("diagnostics/surrogate_alignment_nondegenerate.csv", "evaluation/surrogate_alignment.py",
         "python evaluation/surrogate_alignment.py --code-dir clea/bios --methods joint_retrain,derpp,fairl,fsw,fair_derpp "
         "--suffix _nondegenerate", "That method list reproduces the tracked file byte for byte."),
        ("diagnostics/token_budget_probe.csv", "evaluation/probe_token_budget.py", "python evaluation/probe_token_budget.py", ""),
        ("diagnostics/truncation_summary.csv", "evaluation/measure_truncation.py", "python evaluation/measure_truncation.py", ""),
    ],
    FROZEN: [
        ("results*_summary.csv", f"{BA}/aggregate.py", "cd $FROZEN_CLONE && " + f"python {BA}/aggregate.py --all --seeds {SEEDS}",
         "Run in the frozen-encoder clone that scripts/campaign.sh's last stage builds, then copied here."),
    ],
    SPUR: [
        ("aggregates/results_summary.csv", f"{SA}/aggregate.py", f"python {SA}/aggregate.py --seeds {SEEDS}", ""),
        ("aggregates/runtime_summary.csv", f"{SA}/aggregate.py", f"python {SA}/aggregate.py --seeds {SEEDS}", ""),
        ("aggregates/results_test_summary.csv", f"{SA}/aggregate.py", f"python {SA}/aggregate.py --sync-test-view", ""),
        ("aggregates/results_ablations_summary.csv", f"{SA}/aggregate.py", f"python {SA}/aggregate.py --ablations --seeds {SEEDS}", ""),
        ("aggregates/tradeoff_curves_agg.csv", f"{SA}/aggregate.py", f"python {SA}/aggregate.py --tradeoff --seeds {SEEDS}", ""),
        ("runs/seed*/tradeoff_curves.csv", f"{SS}/sweep_tradeoff.py", f"python {SS}/sweep_tradeoff.py --seed <N>", ""),
        ("aggregates/tuning_summary.csv", f"{SS}/tune.py", f"python {SS}/tune.py --write-config",
         "The same run writes the selection into clea/spurious/config.py."),
        ("diagnostics/environment_sensitivity.csv", "evaluation/emit_environment_sensitivity.py",
         "python evaluation/emit_environment_sensitivity.py", ""),
        ("diagnostics/sensitivity_summary.csv", "evaluation/emit_sensitivity_summary.py", "python evaluation/emit_sensitivity_summary.py", ""),
        ("diagnostics/fsw_reference_summary.csv", "evaluation/fsw_reference.py", "python evaluation/fsw_reference.py", ""),
        ("diagnostics/fsw_runtime_audit.csv", "evaluation/fsw_runtime_audit.py", "python evaluation/fsw_runtime_audit.py --benchmark spurious", ""),
        ("diagnostics/norm_study.csv", "evaluation/norm_study.py",
         "python evaluation/norm_study.py --code-dir <a scratch clone's clea/spurious> --python <interp> --trials 20 --seeds 42",
         "It retrains, so run it only in a scratch clone."),
        ("diagnostics/surrogate_alignment.csv", "evaluation/surrogate_alignment.py",
         "python evaluation/surrogate_alignment.py --code-dir clea/spurious", ""),
        ("diagnostics/replication_summary.csv", None, "", RELEASE + "It holds the cross-platform replication's shifts against "
         "the released numbers, which emit_numbers.py reads."),
        ("diagnostics/runtime_reference_environment.csv", None, "", RELEASE + "It is the runtime table aggregate.py wrote in the "
         "environment that produced the original campaign, kept as emit_environment_sensitivity.py's reference."),
    ],
    RESULTS: [
        *((f"audit/{name}.csv", "evaluation/audit_results.py", f"python evaluation/audit_results.py --expected-seeds {SEEDS}", "")
          for name in ("claim_check", "table_audit", "mechanism_diagnostics", "probe_diagnostics")),
        ("studies/venue_studies.csv", "evaluation/venue_studies.py", "python evaluation/venue_studies.py", ""),
    ],
}


def tracked_csvs() -> list[str]:
    """Every tracked CSV, as a path relative to the root, except those a manifest.json beside them covers."""
    out = git("ls-files", "-z", "*.csv")
    return sorted(p for p in out.split("\0") if p and not (ROOT / p).parent.joinpath("manifest.json").is_file())


def matches(directory: str, rel: str) -> list[dict]:
    return [{"maker": maker, "command": command, **({"note": note} if note else {})}
            for pattern, maker, command, note in SOURCES[directory] if fnmatch.fnmatchcase(rel, pattern)]


def owner(path: str) -> str | None:
    return next((d for d in SOURCES if path.startswith(d + "/")), None)


def problems(csvs: list[str]) -> list[str]:
    """Why the tables do not cover the tracked CSVs exactly once each with an existing maker."""
    owners = {p: owner(p) for p in csvs}
    out = [f"{p}: in no directory with a {NAME} table" for p, d in owners.items() if d is None]
    out += [f"{p}: {n} {NAME} entries cover it, not one" for p, d in owners.items()
            if d and (n := len(matches(d, p[len(d) + 1:]))) != 1]
    for d, entries in SOURCES.items():
        rels = [p[len(d) + 1:] for p, o in owners.items() if o == d]
        out += [f"{d}/{pattern}: covers no tracked CSV" for pattern, *_ in entries
                if not any(fnmatch.fnmatchcase(r, pattern) for r in rels)]
        out += [f"{d}/{pattern}: maker {maker} does not exist" for pattern, maker, *_ in entries
                if maker and not (ROOT / maker).is_file()]
    return out


def manifests(csvs: list[str]) -> dict[Path, str]:
    """{path: JSON text} of each csv_sources.json."""
    return {ROOT / d / NAME: json.dumps({"generated_by": "evaluation/csv_sources.py", "command": "python3 evaluation/csv_sources.py",
                                         "files": {p[len(d) + 1:]: matches(d, p[len(d) + 1:])[0]
                                                   for p in csvs if owner(p) == d}},
                                        indent=1, sort_keys=True) + "\n"
            for d in SOURCES}


def main() -> int:
    csvs = tracked_csvs()
    bad = problems(csvs)
    if bad:
        print("\n".join(bad))
        return 1
    texts = manifests(csvs)
    if check_flag(__doc__.split("\n\n")[0]):
        return check(texts, "python3 evaluation/csv_sources.py")
    write(texts, overwrite=True)  # the manifests track the CSV set, so they are rewritten whenever it changes
    print(f"Wrote {len(texts)} {NAME} manifests ({len(csvs)} CSVs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
