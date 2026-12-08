#!/usr/bin/env python3
"""Import the Bias in Bios control runs and write their paired EO comparisons.

--import DIR copies a study's synced arrays and receipts into results/controls/<study>/; the default writes
per_seed.csv, comparisons.csv and manifest.json from that copy; --check recomputes and diffs.

    uv run --no-project --with numpy --with scipy python evaluation/bios_controls.py --study tok128 --import ~/synced/tok128
    uv run --no-project --with numpy --with scipy python evaluation/bios_controls.py --check
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import SEEDS, check as check_outputs, receipt, rel, sha256, write as write_outputs
from clea.paths import BIOS_RUNS, CONTROLS
from no_retraining import render  # noqa: E402

OUT = CONTROLS
RELEASED = BIOS_RUNS

# tok128: three methods at 128 tokens; training only three changes RNG streams, so its DER++ is not the main run's.
# fsw_fixed32: FSW with seeded batch order, descriptive beside the released FSW. eo_select: re-selected on EO.
# collapse128: the four 32-token-collapsed heads at 128 tokens, seeds 0-2; descriptive, unpaired with tok128,
#   and in another environment than the 32-token table.
STUDIES = {  # refit: the study runs retune_head.py, so each seed holds the memory refit;
             # commit: the one commit every shard must have run, where the launch fixed it
    "tok128": {"methods": ("derpp", "fair_derpp", "fsw"), "compare": (("fair_derpp", "derpp"), ("fsw", "derpp")),
               "rule": True, "released_reference": False, "refit": False, "seeds": SEEDS,
               "commit": "9205f0aa36495249d5612cc4bcf4cf187ac7b34c"},
    "fsw_fixed32": {"methods": ("fsw",), "compare": (), "rule": False, "released_reference": True,
                    "refit": True, "seeds": SEEDS, "commit": None},
    "eo_select": {"methods": ("derpp", "fair_derpp", "fsw"),
                  "compare": (("fair_derpp", "derpp"), ("fsw", "derpp")),
                  "rule": False, "released_reference": False, "refit": True, "seeds": SEEDS, "commit": None},
    "collapse128": {"methods": ("finetune", "agem", "group_dro", "fair_gem"), "compare": (), "rule": False,
                    "released_reference": False, "refit": True, "seeds": (0, 1, 2),
                    "commit": "810d81335267ab597c329aa174c7cb927a0812d5"},
}
# The deployed head is required, and its refit where the study runs one; the rest are optional.
HEAD, REFIT = "results_test.npz", "results_retune.npz"
OPTIONAL = ("results.npz", "results_groups.npy", "results_proj_stats.npy")
# The CLFAIR_* knobs each study's runs set (CLFAIR_TUNED by its file).
KNOBS = {"tok128": {"CLFAIR_BERT_MAXLEN": "128", "CLFAIR_FSW_BATCH_SEED": "run"},
         "fsw_fixed32": {"CLFAIR_FSW_BATCH_SEED": "run"},
         "eo_select": {"CLFAIR_FSW_BATCH_SEED": "run", "CLFAIR_TUNED": "eo_select_tune/tuned.json"},
         "collapse128": {"CLFAIR_BERT_MAXLEN": "128", "CLFAIR_FSW_BATCH_SEED": "run"}}
METRICS = {"BalAcc": "bal_acc", "EO": "eo", "AccParity": "acc_parity", "TPRGap": "tpr",
           "WorstGroup": "worst_group"}

MARGIN, ALPHA, PRECONDITION = -0.01, 0.05, 0.5   # PRECONDITION is also collapse128's floor
BOOT_N, BOOT_SEED = 10_000, 20261109


def home_free(text: str) -> str:
    """The text with the home directory as ~, so no username reaches a tracked file."""
    return text.replace(str(Path.home()), "~")


def final_row_mean(matrix: np.ndarray) -> float:
    """Mean over tasks of the row after the last task; aggregate.py's headline number."""
    T = matrix.shape[0]
    return float(np.nanmean(matrix[T - 1, :T]))


def required(study: str) -> tuple[str, ...]:
    return (HEAD, REFIT) if STUDIES[study]["refit"] else (HEAD,)


def load_head(run_dir: Path, name: str = HEAD) -> dict:
    """{key: {method: [T, T] matrix}} from one seed's results_test.npz (or its refit)."""
    with np.load(run_dir / name, allow_pickle=True) as z:
        return {k: z[k].item() for k in METRICS.values()}


# ---- Import ------------------------------------------------------------------
def _knobs_match(study: str, knobs: dict) -> bool:
    want = KNOBS[study]
    return set(knobs) == set(want) and all(
        knobs[k] == v or (k == "CLFAIR_TUNED" and knobs[k].endswith("/" + v)) for k, v in want.items())


def receipt_problems(study: str, receipts: list[dict]) -> list[str]:
    """Why the receipts do not certify one clean run: every shard exited 0 with the study's knobs on one
    (pinned, if any) commit, covering the study's seeds once each."""
    shard = lambda r: f"shard {r.get('shard')}"
    problems = [f"{shard(r)}: exit code {r.get('exit_code')}" for r in receipts if r.get("exit_code") != 0]
    problems += [f"{shard(r)}: knobs {r.get('knobs')}, expected {KNOBS[study]}"
                 for r in receipts if not _knobs_match(study, r.get("knobs", {}))]
    commits = {r.get("commit") for r in receipts}
    problems += [] if len(commits) == 1 else [f"shards ran different commits: {sorted(map(str, commits))}"]
    pin = STUDIES[study]["commit"]
    problems += [] if pin is None or commits == {pin} else [f"shards ran {sorted(map(str, commits))}, expected {pin}"]
    seeds, want = sorted(int(s) for r in receipts for s in r.get("seeds", [])), list(STUDIES[study]["seeds"])
    return problems + ([] if seeds == want else [f"shards cover seeds {seeds}, expected {want} once each"])


def import_study(study: str, src: Path) -> None:
    dest = OUT / study
    if dest.exists():
        raise SystemExit(f"results/controls/{study}/ exists; an import never overwrites a result")
    missing = [(s, n) for s in STUDIES[study]["seeds"] for n in required(study) if not (src / "runs" / f"seed{s}" / n).is_file()]
    if missing:
        raise SystemExit(f"{src}/runs is missing (seed, file) {missing}")
    receipts = sorted((src / "receipts").glob("*.json")) if (src / "receipts").is_dir() else []
    if not receipts:
        raise SystemExit(f"{src}/receipts/ holds no shard receipt; the run's environment would be unrecorded")
    problems = receipt_problems(study, [json.loads(r.read_text()) for r in receipts])
    if problems:
        raise SystemExit(f"{src}/receipts/ do not certify one clean {study} run:\n  " + "\n  ".join(problems))
    for s, name in ((s, n) for s in STUDIES[study]["seeds"] for n in (HEAD, REFIT, *OPTIONAL)):
        if (src / "runs" / f"seed{s}" / name).is_file():
            (dest / "runs" / f"seed{s}").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "runs" / f"seed{s}" / name, dest / "runs" / f"seed{s}" / name)
    (dest / "receipts").mkdir()
    for r in receipts:
        (dest / "receipts" / r.name).write_text(home_free(r.read_text()))


# ---- Analysis ----------------------------------------------------------------
def method_row(head: dict, refit: dict | None, m: str) -> dict[str, float]:
    """One method on one seed: the deployed head's metrics, plus the refit's EO and balanced accuracy if any."""
    row = {label: final_row_mean(np.asarray(head[key][m], float)) for label, key in METRICS.items()}
    bal = np.asarray(head["bal_acc"][m], float)
    row["OldTaskBalAcc"] = float(np.nanmean(bal[-1, :-1]))   # tasks learned before the last
    row["NewestTaskBalAcc"] = float(bal[-1, -1])
    if refit is not None:
        row["RefitEO"] = final_row_mean(np.asarray(refit["eo"][m], float))
        row["RefitBalAcc"] = final_row_mean(np.asarray(refit["bal_acc"][m], float))
    return row


def per_seed_table(study: str) -> dict[tuple[int, str], dict[str, float]]:
    table = {}
    for s in STUDIES[study]["seeds"]:
        run = OUT / study / "runs" / f"seed{s}"
        head = load_head(run)
        refit = load_head(run, REFIT) if STUDIES[study]["refit"] else None
        table |= {(s, m): method_row(head, refit, m) for m in STUDIES[study]["methods"]}
    return table


def released_fsw_eo() -> dict[int, float]:
    """The released (fixed batch order) FSW's EO per seed, for fsw_fixed32's descriptive comparison."""
    return {s: final_row_mean(np.asarray(load_head(RELEASED / f"seed{s}")["eo"]["fsw"], float)) for s in SEEDS}


def intervals(d: np.ndarray) -> dict[str, float]:
    """Mean, sd, 95% t-interval and 95% percentile bootstrap of paired differences d: [n]."""
    from scipy import stats

    n, mean, sd = len(d), float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(1 - ALPHA / 2, n - 1)) * sd / np.sqrt(n)
    rng = np.random.default_rng(BOOT_SEED)
    boot = d[rng.integers(0, n, size=(BOOT_N, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return {"mean_diff": mean, "sd_diff": sd, "t_lo": mean - half, "t_hi": mean + half,
            "boot_lo": float(lo), "boot_hi": float(hi), "n_a_lower": int((d < 0).sum()),
            "n_a_higher": int((d > 0).sum()), "n_equal": int((d == 0).sum())}


def defined(d: np.ndarray, label: str) -> np.ndarray:
    """d: [n] paired EO differences; all must be defined to be read."""
    undefined = [s for s, v in zip(SEEDS, d) if not np.isfinite(v)]
    if undefined:
        raise SystemExit(f"{label}: deployed-head EO is undefined on seed(s) {undefined}; "
                         "no group pair was measurable, so the comparison cannot be read")
    return d


def comparison_rows(study: str, table: dict) -> list[dict]:
    """One row per pre-declared comparison: the per-seed paired EO difference A - B with its mean,
    95% t-interval and 95% percentile bootstrap, and for tok128 the pre-registered rule (fixed
    before any 128-token result was read, commit 9205f0a): "A does not improve EO over B by more
    than 0.01" holds when both seed-mean balanced accuracies are >= 0.5 and t_lo > -0.01, fails
    when that precondition is met and t_hi < -0.01, and is inconclusive otherwise. The bootstrap
    is about 18% narrower than the t-interval at ten seeds, so the rule does not use it."""
    rows = []
    for a, b in STUDIES[study]["compare"]:
        d = defined(np.array([table[(s, a)]["EO"] - table[(s, b)]["EO"] for s in SEEDS]), f"{a} - {b}")
        bal = {m: float(np.mean([table[(s, m)]["BalAcc"] for s in SEEDS])) for m in (a, b)}
        met = min(bal.values()) >= PRECONDITION
        row = {"comparison": f"{a} - {b}", "metric": "EO", "n_seeds": len(SEEDS),
               f"balacc_{a}": bal[a], f"balacc_{b}": bal[b], **intervals(d), "precondition_met": met}
        if STUDIES[study]["rule"]:
            row["outcome"] = ("holds" if met and row["t_lo"] > MARGIN else
                              "fails" if met and row["t_hi"] < MARGIN else "inconclusive")
        rows.append(row)
    if STUDIES[study]["released_reference"]:
        ref = released_fsw_eo()
        d = defined(np.array([table[(s, "fsw")]["EO"] - ref[s] for s in SEEDS]), "fsw - released fsw")
        rows.append({"comparison": "fsw (run-seeded) - fsw (released, fixed batch order)", "metric": "EO",
                     "n_seeds": len(SEEDS), **intervals(d)})
    return rows


def collapse_rows(study: str, table: dict) -> list[dict]:
    """One row per method: collapse128's reading rule, fixed before its runs started. The head
    still collapses when its balanced accuracy is below 0.5 on every seed, recovers when at or
    above it on every seed, and is mixed otherwise; without recovery, a memory-refit balanced
    accuracy above the floor on every seed puts the collapse in the head, below it on every seed
    in the encoder too. No hypothesis test."""
    seeds, rows = STUDIES[study]["seeds"], []
    for m in STUDIES[study]["methods"]:
        head = np.array([table[(s, m)]["BalAcc"] for s in seeds])
        refit = np.array([table[(s, m)]["RefitBalAcc"] for s in seeds])
        if not (np.isfinite(head).all() and np.isfinite(refit).all()):
            raise SystemExit(f"{m}: balanced accuracy is undefined on a seed of {list(seeds)}")
        outcome = ("still collapses" if (head < PRECONDITION).all() else
                   "recovers" if (head >= PRECONDITION).all() else "mixed")
        where = ("no collapse" if outcome == "recovers" else "head" if (refit >= PRECONDITION).all() else
                 "encoder too" if (refit < PRECONDITION).all() else "mixed")
        rows.append({"method": m, "n_seeds": len(seeds), "balacc_min": float(head.min()),
                     "balacc_max": float(head.max()), "refit_balacc_min": float(refit.min()),
                     "refit_balacc_max": float(refit.max()), "outcome": outcome, "collapse_in": where})
    return rows


def build(study: str) -> dict[str, str]:
    table = per_seed_table(study)
    seeds_rows = [{"seed": s, "method": m, **v} for (s, m), v in table.items()]
    if study == "collapse128":
        return {"per_seed.csv": render(seeds_rows), "outcomes.csv": render(collapse_rows(study, table))}
    return {"per_seed.csv": render(seeds_rows), "comparisons.csv": render(comparison_rows(study, table))}


# ---- Provenance and CLI ------------------------------------------------------
def manifest(study: str, outputs: dict[str, str]) -> str:
    import scipy

    inputs = {str(p.relative_to(OUT / study)): p for p in sorted((OUT / study).rglob("*"))
              if p.is_file() and p.suffix in (".npz", ".npy", ".json") and p.parent.name != study}
    if STUDIES[study]["released_reference"]:  # the released arrays the reference row reads
        inputs |= {f"released/seed{s}/{HEAD}": RELEASED / f"seed{s}" / HEAD for s in SEEDS}
    return receipt(home_free(" ".join(["python", *sys.argv])), {n: sha256(p.read_bytes()) for n, p in inputs.items()},
                   outputs, numpy=np.__version__, scipy=scipy.__version__,
                   rule={"margin": MARGIN, "alpha": ALPHA, "precondition_balacc": PRECONDITION,
                         "bootstrap_resamples": BOOT_N, "bootstrap_seed": BOOT_SEED, "interval_for_rule": "t"})


def write(study: str) -> None:
    outputs = build(study)
    write_outputs({**{OUT / study / n: t for n, t in outputs.items()},
                   OUT / study / "manifest.json": manifest(study, outputs)})
    print(f"Wrote {rel(OUT / study)}/ ({', '.join(outputs)})")


def check() -> int:
    studies = [s for s in STUDIES if (OUT / s / "runs").is_dir()]
    return check_outputs({OUT / s / n: t for s in studies for n, t in build(s).items()},
                         "python evaluation/bios_controls.py --study <study>")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--study", choices=sorted(STUDIES))
    ap.add_argument("--import", dest="src", type=Path, help="a synced study directory holding runs/ and receipts/")
    ap.add_argument("--check", action="store_true", help="recompute every imported study and diff")
    args = ap.parse_args()
    if args.check:
        return check()
    if args.study is None:
        ap.error("--study is required unless --check")
    if args.src is not None:
        import_study(args.study, args.src.expanduser())
    write(args.study)
    return 0


if __name__ == "__main__":
    sys.exit(main())
