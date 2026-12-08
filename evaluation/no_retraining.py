#!/usr/bin/env python3
"""The control studies that need no retraining, from tracked per-seed arrays and summaries.

Writes four CSVs and manifest.json to results/controls/no_retraining/. Retention at t is mean_i<t(acc[t, i] - acc[i, i]);
the utility alarm fires below -acc_tol, the disparity alarm when the mean past-task gap exceeds gap_tol.

    uv run --no-project --with numpy python evaluation/no_retraining.py [--check]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import check, csv_text, read_csv, receipt, rel, sha256, write
from clea.paths import AUDIT, BIOS_AGG, BIOS_RUNS, NO_RETRAINING, SPURIOUS_AGG

ACC_TOLS = np.round(np.arange(0.01, 0.2001, 0.01), 2)
GAP_TOLS = np.round(np.arange(0.02, 0.3001, 0.02), 2)
HEADLINE = (0.10, 0.15)   # E4's reported acc_tol and gap_tol
COLLAPSED_BELOW = 0.30    # E3's deployed-head BalAcc cut for "collapsed"
INPUTS: dict[str, str] = {}


# ---- Inputs ----------------------------------------------------------------
def _record(path: Path) -> Path:
    INPUTS[rel(path)] = sha256(path.read_bytes())
    return path


def _npz(path: Path):
    return np.load(_record(path), allow_pickle=True)


def _rows(path: Path) -> list[dict]:
    return read_csv(_record(path))


def spurious_trajectories() -> tuple[list[int], dict[str, dict[str, np.ndarray]]]:
    """{method: {metric: [S, T, T]}} from results_agg.npz; `eo` is AP, `eo_true` textbook EO, best group = worst + AP."""
    agg = _npz(SPURIOUS_AGG / "results_agg.npz")
    keys = {"bal_acc": "bal_acc", "ap": "eo", "eo": "eo_true", "worst": "worst_group"}
    traj = {}
    for m in (str(x) for x in agg["methods"]):
        traj[m] = {k: agg[f"{src}__{m}__per_seed"].astype(float) for k, src in keys.items()}
        traj[m]["best"] = traj[m]["worst"] + traj[m]["ap"]
    return [int(s) for s in agg["seeds"]], traj


def bios_trajectories(stem: str = "results") -> tuple[list[int], dict[str, dict[str, np.ndarray]]]:
    """{method: {metric: [S, T, T]}} from runs/seed*/<stem>.npz; `eo` is equalized odds, `acc_parity` AP."""
    dirs = sorted(BIOS_RUNS.glob("seed*"), key=lambda p: int(p.name[4:]))
    runs = [_npz(d / f"{stem}.npz") for d in dirs]
    keys = {"bal_acc": "bal_acc", "ap": "acc_parity", "eo": "eo", "worst": "worst_group"}
    traj = {
        m: {k: np.stack([r[src].item()[m] for r in runs]).astype(float) for k, src in keys.items()}
        for m in (str(x) for x in runs[0]["methods"])
    }
    return [int(d.name[4:]) for d in dirs], traj


def add_bios_groups(seeds: list[int], traj: dict) -> None:
    """Add each group's accuracy [S, T, T] and best = their max; fails if stored worst is not the lower group."""
    groups = [_npz(BIOS_RUNS / f"seed{s}/results_groups.npy").item() for s in seeds]
    for m, d in traj.items():
        d["group0"] = np.stack([g[m][0] for g in groups]).astype(float)
        d["group1"] = np.stack([g[m][1] for g in groups]).astype(float)
        d["best"] = np.fmax(d["group0"], d["group1"])
        gap = np.nanmax(np.abs(np.fmin(d["group0"], d["group1"]) - d["worst"]))
        assert gap < 1e-9, f"bios {m}: worst_group differs from min(group0, group1) by {gap}"


# ---- Monitor series --------------------------------------------------------
def past_mean(m: np.ndarray) -> np.ndarray:
    """Nanmean of m[:, t, i] over i < t, as E4 does. m: [S, T, T] -> [S, T], NaN at t = 0."""
    T = m.shape[1]
    use = np.tril(np.ones((T, T), dtype=bool), k=-1) & ~np.isnan(m)  # [S, T, T]
    n = use.sum(axis=2)                                                # [S, T]
    return np.where(n > 0, np.where(use, m, 0.0).sum(axis=2) / np.maximum(n, 1), np.nan)


def retention_drop(acc: np.ndarray) -> np.ndarray:
    """Mean of acc[:, t, i] - acc[:, i, i] over past tasks. acc: [S, T, T] -> [S, T]."""
    diag = np.diagonal(acc, axis1=1, axis2=2)  # [S, T]
    return past_mean(acc - diag[:, None, :])


def first_true(fired: np.ndarray) -> np.ndarray:
    """Index of the first True per row, or NaN. fired: [S, T] -> [S]."""
    return np.where(fired.any(axis=1), fired.argmax(axis=1), np.nan)


def _mean_finite(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else float("nan")


def alarm_outcomes(drop: np.ndarray, gap: np.ndarray, acc_tol: float, gap_tol: float) -> dict:
    """Seed counts per alarm outcome. drop, gap: [S, T]; NaN never fires, as in E4."""
    util, disp = drop < -acc_tol, gap > gap_tol  # [S, T]
    u, d = util.any(axis=1), disp.any(axis=1)    # [S]
    fu, fd = first_true(util), first_true(disp)
    return {
        "n_seeds": len(u),
        "utility_only": int((u & ~d).sum()),
        "disparity_only": int((~u & d).sum()),
        "both": int((u & d).sum()),
        "neither": int((~u & ~d).sum()),
        "both_same_checkpoint": int((util & disp).any(axis=1).sum()),
        "disparity_first": int((d & (np.isnan(fu) | (fd < fu))).sum()),
        "mean_first_utility": _mean_finite(fu),
        "mean_first_disparity": _mean_finite(fd),
    }


# ---- Studies ---------------------------------------------------------------
def study_alarm_grid(benches: dict) -> list[dict]:
    return [{"benchmark": bench, "method": m, "gap_metric": metric, "acc_tol": a, "gap_tol": g,
             **alarm_outcomes(retention_drop(d["bal_acc"]), past_mean(d[metric]), a, g)}
            for bench, traj in benches.items() for m, d in traj.items()
            for metric in ("ap", "eo") for a in ACC_TOLS for g in GAP_TOLS]


def _trajectory_rows(bench: str, method: str, seeds: list[int], d: dict) -> list[dict]:
    series = {"retention_drop": retention_drop(d["bal_acc"])}
    series |= {f"past_{k}": past_mean(d[k])
               for k in ("ap", "eo", "worst", "best", "group0", "group1") if k in d}
    S, T = series["retention_drop"].shape
    return [{"benchmark": bench, "method": method, "seed": seeds[s], "checkpoint": t,
             **{k: v[s, t] for k, v in series.items()}}
            for s in range(S) for t in range(1, T)]


def study_group_trajectory(benches: dict, seeds: dict) -> list[dict]:
    return [r for bench, traj in benches.items() for m, d in traj.items()
            for r in _trajectory_rows(bench, m, seeds[bench], d)]


def _final_alarms(stem: str) -> dict[str, dict]:
    """Seeds whose final past-task gap exceeds gap_tol, per method; test and refit arrays keep only the final row."""
    seeds, traj = bios_trajectories(stem)
    g = HEADLINE[1]
    for m, d in traj.items():
        assert np.isfinite(d["bal_acc"][:, -1]).all(), f"{stem} {m}: final row has NaN"
    return {m: {"alarm_seeds": len(seeds),
                "final_ap_alarm": int((past_mean(d["ap"])[:, -1] > g).sum()),
                "final_eo_alarm": int((past_mean(d["eo"])[:, -1] > g).sum())}
            for m, d in traj.items()}


# Summary column stems: the aggregate summaries and ttbudget_summary.csv name metrics differently.
SUMMARY_COLS = {"acc": "Acc", "bal_acc": "BalAcc", "worst_group": "WorstGroup",
                "ap": "AccParity", "eo": "EO"}
TTB_COLS = {"acc": "acc", "bal_acc": "bal_acc", "worst_group": "worst_group",
            "ap": "acc_parity", "eo": "eo"}


def _summary_row(method: str, head: str, source: str, r: dict, cols: dict) -> dict:
    return {"method": method, "head": head, "source": source, "n_seeds": int(r["n_seeds"]),
            **{k: float(r[f"{v}_mean"]) for k, v in cols.items()}}


def study_refit_table() -> list[dict]:
    """Bias in Bios heads side by side with each source's seed count; class coverage is not tracked."""
    heads = {"deployed": "results_test", "memory_refit": "results_retune"}
    rows = []
    for head, stem in heads.items():
        summary = {r["method"]: r for r in _rows(BIOS_AGG / f"{stem}_summary.csv")}
        alarms = _final_alarms(stem)
        rows += [_summary_row(m, head, f"{stem}_summary.csv", summary[m], SUMMARY_COLS)
                 | alarms[m] for m in alarms]
    ttb = _rows(BIOS_AGG / "ttbudget_summary.csv")
    budgets = sorted({int(r["budget"]) for r in ttb})
    rows += [_summary_row(r["method"], f"ttbudget_{r['budget']}", "ttbudget_summary.csv", r,
                          TTB_COLS)
             for r in ttb if int(r["budget"]) in (budgets[0], budgets[-1])]
    deployed = {r["method"]: r["bal_acc"] for r in rows if r["head"] == "deployed"}
    return [r | {"collapsed": deployed[r["method"]] < COLLAPSED_BELOW} for r in rows]


def _column_mean(rows: list[dict], col: str) -> float:
    return _mean_finite([float(r[col]) for r in rows if r[col] != ""])


def study_projection_rates() -> list[dict]:
    """Per-step projection and realized-step rates, plus each Bias in Bios seed's per-task firing rate."""
    cols = ("safety_proj_rate", "mem_proj_rate", "realized_safety_rate",
            "realized_mem_rate", "realized_cos_update")
    groups: dict[tuple, list] = {}
    for r in _rows(AUDIT / "mechanism_diagnostics.csv"):
        groups.setdefault((r["benchmark"], r["method"]), []).append(r)
    rows = [{"benchmark": b, "method": m, "source": rel(AUDIT / "mechanism_diagnostics.csv"),
             "n_seeds": len({r["seed"] for r in rs}), **{c: _column_mean(rs, c) for c in cols}}
            for (b, m), rs in sorted(groups.items())]
    seeds, _ = bios_trajectories()
    stats = [_npz(BIOS_RUNS / f"seed{s}/results_proj_stats.npy").item() for s in seeds]
    return rows + [{"benchmark": "bios", "method": m, "source": "runs/seed*/results_proj_stats.npy",
                    "n_seeds": len(seeds),
                    "safety_proj_rate": _mean_finite([t["safety_proj_rate"]
                                                      for st in stats for t in st[m].values()])}
                   for m in ("fair_gem", "fair_derpp")]  # FSW reweights; it has no projection


# ---- Outputs ---------------------------------------------------------------
def _fmt(v):
    return f"{float(v):.6f}" if isinstance(v, (float, np.floating)) else v


def render(rows: list[dict]) -> str:
    return csv_text([{k: _fmt(v) for k, v in r.items()} for r in rows])


def build() -> dict[str, str]:
    seeds_s, spur = spurious_trajectories()
    seeds_b, bios = bios_trajectories()
    add_bios_groups(seeds_b, bios)
    benches, seeds = {"spurious": spur, "bios": bios}, {"spurious": seeds_s, "bios": seeds_b}
    return {
        "alarm_grid.csv": render(study_alarm_grid(benches)),
        "group_trajectory.csv": render(study_group_trajectory(benches, seeds)),
        "refit_table.csv": render(study_refit_table()),
        "projection_rates.csv": render(study_projection_rates()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="regenerate in memory and diff against the tracked files")
    args = ap.parse_args()
    outputs = build()
    if args.check:
        return check({NO_RETRAINING / n: t for n, t in outputs.items()}, "python evaluation/no_retraining.py")
    write({**{NO_RETRAINING / n: t for n, t in outputs.items()},
           NO_RETRAINING / "manifest.json": receipt(" ".join(["python", *sys.argv]), dict(sorted(INPUTS.items())),
                                                    outputs, numpy=np.__version__)})
    print(f"Wrote {rel(NO_RETRAINING)}/ ({len(outputs)} studies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
