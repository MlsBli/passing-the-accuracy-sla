#!/usr/bin/env python3
"""control_runs.py — the Spurious Shift control studies, trained per seed on CPU.

A job is one (study, cell, seed), each method reseeded and trained alone, so these runs replicate train.py, not reproduce it.
Writes seed<N>.npz + .json receipts under an absolute --root, never runs/. Dry run without --execute or --aggregate.
    python scripts/spurious/control_runs.py --root /abs/path [--studies ...] [--tune] --execute [--jobs 6] [--resume]
    python scripts/spurious/control_runs.py --root /abs/path [--studies ...] --aggregate   # -> results/controls/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths

CODE = Path(__file__).resolve().parent
REPO = paths.ROOT
SEEDS = list(range(10))
PENALTY_LAMBDAS = [round(10 ** (-1 + 4 * i / 14), 4) for i in range(15)]
FACTOR_METHODS = ["finetune", "der_pp", "fair_derpp", "joint_retrain"]
METRICS = ("bal_acc", "ap", "eo", "group0", "group1")
SPLIT_KEYS = ("X_train", "y_train", "s_train", "X_test", "y_test", "s_test")


ALL_METHODS = ["joint_retrain", "finetune", "agem", "der_pp", "group_dro", "fairl", "fsw",
               "fair_gem", "fair_derpp"]
WEIGHT_TUNED = "GroupDRO,DER++,FAIRL,FSW,FAIR-GEM,Fair-DER++"  # every study with free parameters
RETUNE_WEIGHTS = (0.25, 1.5)

# {study: {cell: (generator factors, methods)}}
PHASE1 = {
    "projection": {"2x2": ({}, ["der_pp", "derpp_coef_off", "derpp_coef_on",
                                "fair_derpp_off", "fair_derpp"])},
    "penalty": {"lambda_sweep": ({}, [f"penalty_{lam:g}" for lam in PENALTY_LAMBDAS])},
    "factors": {f"rot{r}_dec{d}_esc{e}": ({"rotation": bool(r), "decline": bool(d), "escalation": bool(e)},
                                          FACTOR_METHODS) for r, d, e in product((1, 0), repeat=3)},
}
PHASE2 = {
    "penalty_tuned": {"tuned": ({}, ["der_pp", "fair_derpp", "penalty_tuned"])},
    "post_adam": {"main": ({}, ["fair_gem", "fair_gem_post", "fair_derpp", "fair_derpp_post"])},
    "weight_retune": {f"w{w:g}": ({}, ALL_METHODS) for w in RETUNE_WEIGHTS},
}
PHASE3 = {"penalty_joint": {"tuned": ({}, ["penalty_joint"])},
          "post_adam_tuned": {"tuned": ({}, ["fair_gem_post", "fair_derpp_post"])}}
STUDIES = PHASE1 | PHASE2 | PHASE3
GROUPS = {"projection_penalty_drift": PHASE1, "tuned_penalty_post_adam": PHASE2,  # paths.SPURIOUS_CONTROLS[group]
          "joint_penalty_retuned_post_adam": PHASE3}
# {(study, cell): tune.py arguments}. Its jobs train under CLFAIR_TUNED=<root>/<study>/<cell>/tuned.json.
TUNING = {("penalty_tuned", "tuned"): ["--methods", "DER++-Penalty"],
          ("penalty_joint", "tuned"): ["--methods", "DER++-Penalty-joint"],
          ("post_adam_tuned", "tuned"): ["--methods", "FAIR-GEM-post,Fair-DER++-post"]} | {
    ("weight_retune", f"w{w:g}"): ["--methods", WEIGHT_TUNED, "--fair-weight", str(w)] for w in RETUNE_WEIGHTS}
STUDY_ENV = {"post_adam": {"CLFAIR_STEP_DIAG": "1"}, "post_adam_tuned": {"CLFAIR_STEP_DIAG": "1"}}  # numerics-free: it only records the realized step


def all_jobs(studies: list[str], seeds: list[int]) -> list[tuple[str, str, int]]:
    return [(s, c, seed) for s in studies for c in STUDIES[s] for seed in seeds]


def job_path(root: Path, job: tuple[str, str, int]) -> Path:
    study, cell, seed = job
    return root / study / cell / f"seed{seed}.npz"


def _home_to_tilde(text: str) -> str:
    """Recorded paths name no user."""
    return text.replace(str(Path.home()), "~")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout.strip()


# ---- One job (imports torch) -------------------------------------------------
def method_builders() -> dict[str, tuple]:
    """{name: (input_dim -> model, kind)}. kind: "plain" takes no group labels, "grouped" takes them,
    "replay" also keeps a memory through remember(). Constructor arguments match train.py's.
    """
    from clea.spurious import config as cfg
    from clea.spurious.baselines_fairness import FAIRL, GroupDRO
    from clea.spurious.baselines_neural import AGEM, DERpp, Finetune, JointRetrain
    from clea.spurious.derpp_penalty import DERppPenalty
    from clea.spurious.fairderpp import FairDERpp
    from clea.spurious.fairgem import FAIRGEM
    from clea.spurious.fsw import FSW

    derpp_coef = {"alpha": cfg.DERPP_ALPHA, "beta": cfg.DERPP_BETA}
    fair_gem = lambda d, **kw: FAIRGEM(d, use_topk_dro=False, use_disparity=True, dynamic_eps=True, **kw)  # noqa: E731
    builders = {
        "finetune": (Finetune, "plain"),
        "joint_retrain": (JointRetrain, "plain"),
        "agem": (AGEM, "replay"),
        "der_pp": (DERpp, "replay"),
        "group_dro": (GroupDRO, "grouped"),
        "fairl": (FAIRL, "replay"),
        "fsw": (FSW, "replay"),
        "fair_gem": (fair_gem, "replay"),
        # Post arms read their own keys, equal to the released ones unless post_adam_tuned sets them.
        "fair_gem_post": (lambda d: fair_gem(d, post_adam=True, alpha=cfg.FAIRGEM_POST_ALPHA,
                                             beta=cfg.FAIRGEM_POST_BETA), "replay"),
        "fair_derpp": (FairDERpp, "replay"),
        "fair_derpp_post": (lambda d: FairDERpp(d, post_adam=True, alpha=cfg.FAIRDERPP_POST_ALPHA,
                                                beta=cfg.FAIRDERPP_POST_BETA, eps_alpha=cfg.FAIRDERPP_POST_EPS_ALPHA,
                                                eps_beta=cfg.FAIRDERPP_POST_EPS_BETA), "replay"),
        "fair_derpp_off": (lambda d: FairDERpp(d, project=False), "replay"),
        "derpp_coef_on": (lambda d: FairDERpp(d, **derpp_coef), "replay"),
        "derpp_coef_off": (lambda d: FairDERpp(d, project=False, **derpp_coef), "replay"),
        "penalty_tuned": (lambda d: DERppPenalty(d, fairness_weight=cfg.DERPP_FAIR_LAMBDA), "replay"),
        "penalty_joint": (lambda d: DERppPenalty(d, alpha=cfg.PENALTY_JOINT_ALPHA, beta=cfg.PENALTY_JOINT_BETA,
                                                 fairness_weight=cfg.PENALTY_JOINT_LAMBDA), "replay"),
    }
    return builders | {f"penalty_{lam:g}": (lambda d, lam=lam: DERppPenalty(d, fairness_weight=lam), "replay")
                       for lam in PENALTY_LAMBDAS}


def score(model, tasks: list[dict], t: int, out: dict, name: str) -> None:
    """Fills row t of the method's [T, T] matrices from every seen task's test split."""
    from sklearn.metrics import balanced_accuracy_score
    from clea.spurious.metrics import accuracy_parity_gap, equalized_odds_gap, per_group_accuracy

    for e, task in enumerate(tasks[: t + 1]):
        y, s = task["y_test"], task["s_test"]
        pred = model.predict(task["X_test"])
        groups = per_group_accuracy(y, pred, s)  # drops a group below min_group_size
        values = {"bal_acc": balanced_accuracy_score(y, pred), "ap": accuracy_parity_gap(y, pred, s),
                  "eo": equalized_odds_gap(y, pred, s), "group0": groups.get(0, float("nan")),
                  "group1": groups.get(1, float("nan"))}
        for k, v in values.items():
            out[f"{k}__{name}"][t, e] = v


def train_method(name: str, build, kind: str, tasks: list[dict], seed: int,
                 out: dict) -> tuple[float, list[dict]]:
    """Training seconds and the method's proj_stats after each task (empty without projections)."""
    from clea.spurious import runctx

    runctx.apply_seed(seed)
    model = build(tasks[0]["X_train"].shape[1])
    seconds, stats = 0.0, []
    for t, task in enumerate(tasks):
        start = time.perf_counter()
        labels = (task["s_train"],) if kind != "plain" else ()
        model.train_task(task["X_train"], task["y_train"], *labels)
        if kind == "replay":
            model.remember(task["X_train"], task["y_train"], task["s_train"])
        seconds += time.perf_counter() - start
        stats.append(dict(getattr(model, "proj_stats", {})))
        score(model, tasks, t, out, name)
    return seconds, stats


def data_checksum(tasks: list[dict]) -> str:
    h = hashlib.sha256()
    for task in tasks:
        for k in SPLIT_KEYS:
            h.update(task[k].tobytes())
    return h.hexdigest()


def environment() -> dict:
    """Software and hardware a receipt was made under: versions, CPU, BLAS, threads, commit."""
    import numpy
    import optuna
    import sklearn
    import torch

    torch_blas = next(f for f in torch.__config__.show().replace(",", "\n").split() if f.startswith("BLAS_INFO="))
    return {"python": platform.python_version(), "torch": torch.__version__,
            "numpy": numpy.__version__, "sklearn": sklearn.__version__, "optuna": optuna.__version__,
            "machine": platform.machine(), "platform": platform.platform(), "cpu": cpu_model(),
            "torch_blas": torch_blas.split("=", 1)[1],
            "numpy_blas": numpy.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
            "torch_threads": torch.get_num_threads(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no"))}


def cpu_model() -> str:
    """sysctl on macOS, /proc/cpuinfo on Linux."""
    if sys.platform == "darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, check=True).stdout.strip()
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    return next(line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))


def run_job(root: Path, job: tuple[str, str, int]) -> None:
    """Trains a job's methods and writes its .npz and receipt. The .npz lands last."""
    import numpy as np
    from clea.spurious import runctx
    from clea.spurious.data import get_spurious_tasks

    study, cell, seed = job
    assert runctx.effective_seed() == seed, (
        f"worker for seed {seed} sees effective seed {runctx.effective_seed()}: "
        "it was started without --seed, so the replay memory would use cfg.SEED")
    factors, methods = STUDIES[study][cell]
    start = time.time()
    tasks, _ = get_spurious_tasks(seed=runctx.data_seed(seed), **factors)
    T = len(tasks)
    out = {f"{k}__{m}": np.full((T, T), np.nan) for k in METRICS for m in methods}
    builders = method_builders()
    trained = {m: train_method(m, *builders[m], tasks, seed, out) for m in methods}
    dest = job_path(root, job)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tuned = os.environ.get("CLFAIR_TUNED")
    receipt = {"command": _home_to_tilde(" ".join([sys.executable, *sys.argv])), "job": list(job),
               "factors": factors, "methods": methods,
               "train_seconds": {m: v[0] for m, v in trained.items()},
               "proj_stats": {m: v[1] for m, v in trained.items() if any(v[1])},
               "knobs": {k: _home_to_tilde(v) for k, v in sorted(os.environ.items()) if k.startswith("CLFAIR_")},
               "tuned": json.loads(Path(tuned).read_text()) if tuned else None,
               "elapsed_seconds": time.time() - start, "data_sha256": data_checksum(tasks),
               "environment": environment()}
    dest.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    tmp = dest.parent / f".{dest.name}"
    np.savez(tmp, methods=np.array(methods), states=np.array([t["state"] for t in tasks]), **out)
    tmp.replace(dest)


# ---- Launching -------------------------------------------------------------
def tuned_path(root: Path, study: str, cell: str) -> Path:
    return root / study / cell / "tuned.json"


def job_env(root: Path, job: tuple[str, str, int], env: dict) -> dict:
    """env plus the job's study knobs, and CLFAIR_TUNED when its cell was tuned first."""
    study, cell, _ = job
    extra = STUDY_ENV.get(study, {})
    if (study, cell) in TUNING:
        extra = extra | {"CLFAIR_TUNED": str(tuned_path(root, study, cell))}
    return env | extra


def logged_run(cmd: list[str], log: Path, env: dict, label: str) -> int:
    """Runs cmd from this folder with its output in log; prints label with the outcome."""
    with log.open("w") as fh:
        code = subprocess.run(cmd, cwd=CODE, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"{'done  ' if code == 0 else 'FAILED'}  {label}", flush=True)
    return code


def run_pool(root: Path, items: list, run_one, workers: int) -> int:
    """run_one(item, env) for every item, one single-threaded process each, `workers` at a time.
    A study sets its own CLFAIR_ knobs (STUDY_ENV, TUNING), so an inherited one is refused."""
    inherited = sorted(k for k in os.environ if k.startswith("CLFAIR_"))
    if inherited:
        raise SystemExit(f"{inherited} set in the environment; a study sets its own knobs")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(lambda item: run_one(item, env), items))
    failed = [item for item, code in zip(items, codes) if code]
    if failed:
        raise SystemExit(f"{len(failed)} failed, logs in {root}/logs: {failed}")
    print(f"all {len(items)} finished")
    return 0


def run_subprocess(root: Path, job: tuple[str, str, int], env: dict) -> int:
    study, cell, seed = job
    cmd = [sys.executable, str(Path(__file__).resolve()), "--root", str(root),
           "--job", f"{study}:{cell}:{seed}", "--seed", str(seed)]
    return logged_run(cmd, root / "logs" / f"{study}__{cell}__seed{seed}.log", job_env(root, job, env),
                      f"{study}/{cell}/seed{seed}")


# ---- Aggregation -----------------------------------------------------------
def final_metrics(d, method: str) -> dict:
    """Final-checkpoint means over all tasks, plus retention and AP on past tasks."""
    import numpy as np

    m = {k: d[f"{k}__{method}"] for k in METRICS}  # each [T, T]
    T = m["bal_acc"].shape[0]
    last = lambda x: float(np.nanmean(x[T - 1]))  # noqa: E731
    past = lambda x: float(np.nanmean(x[T - 1, : T - 1]))  # noqa: E731
    return {"bal_acc": last(m["bal_acc"]), "ap": last(m["ap"]), "eo": last(m["eo"]),
            "worst_group": last(np.fmin(m["group0"], m["group1"])),
            "best_group": last(np.fmax(m["group0"], m["group1"])),
            "retention_drop": past(m["bal_acc"] - np.diag(m["bal_acc"])[None, :]),
            "past_ap": past(m["ap"])}


def realized_rate(receipt: dict, method: str) -> float:
    """Mean over tasks of the realized-step safety rate the step diagnostic recorded, or NaN."""
    rates = [t["realized_safety_rate"] for t in receipt.get("proj_stats", {}).get(method, [])
             if "realized_safety_rate" in t]
    return sum(rates) / len(rates) if rates else float("nan")


def job_rows(root: Path, job: tuple[str, str, int], phase2: bool) -> tuple[list[dict], dict]:
    import numpy as np

    path = job_path(root, job)
    receipt = json.loads(path.with_suffix(".json").read_text())
    d = np.load(path)
    rows = [{"study": job[0], "cell": job[1], "method": str(m), "seed": job[2],
             "train_seconds": receipt["train_seconds"][str(m)], **final_metrics(d, str(m))}
            | ({"realized_safety_rate": realized_rate(receipt, str(m))} if phase2 else {})
            for m in d["methods"]]
    return rows, receipt["environment"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell_provenance(root: Path, study: str, cell: str) -> dict:
    """What a cell's jobs trained under: the CLFAIR_ knobs and tuned values in their receipts
    (one set per cell), and for a tuned cell the tune.py command and its outputs' hashes."""
    receipts = [json.loads(job_path(root, (study, cell, seed)).with_suffix(".json").read_text())
                for seed in SEEDS]
    knobs = {json.dumps(r["knobs"], sort_keys=True) for r in receipts}
    tuned = {json.dumps(r["tuned"], sort_keys=True) for r in receipts}
    if len(knobs) > 1 or len(tuned) > 1:
        raise SystemExit(f"{study}/{cell}: its seeds trained under different knobs or tuned values")
    out = {"knobs": json.loads(knobs.pop()), "tuned": json.loads(tuned.pop())}
    if (study, cell) not in TUNING:
        return out
    log = root / "logs" / f"tune__{study}__{cell}.log"
    return out | {"tune_command": _home_to_tilde(" ".join(tune_command(root, study, cell))),
                  "sha256": {p.name: sha256(p) for p in
                             (tuned_path(root, study, cell), root / study / cell / "tune.db", log)}}


def study_group(studies: list[str]) -> str:
    """The results/ folder a set of studies aggregates into; studies from two groups never mix."""
    groups = [name for name, members in GROUPS.items() if set(studies) <= set(members)]
    if not groups:
        raise SystemExit(f"--studies mixes groups; aggregate one of {[list(g) for g in GROUPS.values()]} at a time")
    return groups[0]


def aggregate(root: Path, studies: list[str]) -> int:
    """Writes paths.SPURIOUS_CONTROLS[group]/per_seed.csv and manifest.json from a complete run of one study group."""
    import csv

    group = study_group(studies)
    OUT = paths.SPURIOUS_CONTROLS[group]
    todo = all_jobs(list(GROUPS[group]), SEEDS)
    missing = [j for j in todo if not job_path(root, j).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(todo)} jobs have no output yet: {missing[:5]}")
    if OUT.exists():
        raise SystemExit(f"{OUT.relative_to(REPO)}/ exists. Delete it to regenerate.")
    results = [job_rows(root, j, group != "projection_penalty_drift") for j in todo]
    rows = [r for rs, _ in results for r in rs]
    OUT.mkdir(parents=True)
    with (OUT / "per_seed.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()}
                         for r in rows)
    envs = {json.dumps(env, sort_keys=True) for _, env in results}
    manifest = {"command": _home_to_tilde(" ".join(["python", *sys.argv])),
                "run_root": _home_to_tilde(str(root)),
                "jobs": len(todo), "environments": [json.loads(e) for e in sorted(envs)],
                "aggregated_on": environment(),
                "cells": {f"{s}/{c}": cell_provenance(root, s, c) for s, c in sorted({j[:2] for j in todo})},
                "inputs": {str(f.relative_to(root)): sha256(f) for j in todo
                           for f in (job_path(root, j), job_path(root, j).with_suffix(".json"))}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(rows)} rows to {OUT.relative_to(REPO)}/per_seed.csv")
    return 0


# ---- Tuning ----------------------------------------------------------------
def tune_command(root: Path, study: str, cell: str) -> list[str]:
    """tune.py for one cell: its selection to <cell>/tuned.json, its trials to <cell>/tune.db."""
    return [sys.executable, "tune.py", *TUNING[(study, cell)], "--fresh",
            "--out-json", str(tuned_path(root, study, cell)), "--db", str(root / study / cell / "tune.db")]


def tune_cells(root: Path, args) -> int:
    """Runs the requested studies' tuning, one single-threaded process per cell. Dry run by default."""
    cells = [(s, c) for s in args.studies for c in STUDIES[s] if (s, c) in TUNING]
    if not cells:
        raise SystemExit(f"none of {args.studies} tunes first; tuned studies: {sorted({s for s, _ in TUNING})}")
    done = [cell for cell in cells if tuned_path(root, *cell).exists()]
    if done and not args.resume:
        raise SystemExit(f"{done} already have tuned.json under {root}. Pass --resume to skip them.")
    todo = [cell for cell in cells if cell not in done]
    for s, c in todo:
        print("  " + _home_to_tilde(" ".join(tune_command(root, s, c))))
    if not args.execute:
        print(f"dry run: {len(todo)} tuning job(s). Pass --execute to start them.")
        return 0
    return run_pool(root, todo, lambda cell, env: tune_one(root, cell, env), args.jobs)


def tune_one(root: Path, cell: tuple[str, str], env: dict) -> int:
    (root / cell[0] / cell[1]).mkdir(parents=True, exist_ok=True)
    return logged_run(tune_command(root, *cell), root / "logs" / f"tune__{cell[0]}__{cell[1]}.log", env,
                      f"tune {cell[0]}/{cell[1]}")


# ---- CLI -------------------------------------------------------------------
def checked_root(path: str) -> Path:
    root = Path(path)
    if not root.is_absolute():
        raise SystemExit(f"--root must be an absolute path, got {path}")
    if root.resolve().is_relative_to(REPO):
        raise SystemExit(f"--root {root} is inside the repository. Runs go outside it.")
    return root


def plan(root: Path, args) -> list:
    todo = all_jobs(args.studies, args.seeds)
    done = [j for j in todo if job_path(root, j).exists()]
    if done and not args.resume:
        raise SystemExit(f"{len(done)} of {len(todo)} jobs already have outputs under {root}. "
                         "Pass --resume to skip them.")
    pending = [j for j in todo if j not in done]
    untuned = sorted({(s, c) for s, c, _ in pending if (s, c) in TUNING and not tuned_path(root, s, c).exists()})
    if untuned and args.execute:
        raise SystemExit(f"{untuned} must be tuned first: rerun with --tune")
    for study in args.studies:
        n = sum(1 for j in pending if j[0] == study)
        print(f"  {study:<11} {len(STUDIES[study])} cell(s) x {len(args.seeds)} seeds: {n} pending")
    return pending


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="absolute run root outside the repository")
    ap.add_argument("--studies", nargs="+", choices=list(STUDIES), default=list(PHASE1),
                    help="default: the first three; the later three are named explicitly")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--execute", action="store_true", help="start the jobs (default: dry run)")
    ap.add_argument("--resume", action="store_true", help="skip jobs that already have outputs")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--aggregate", action="store_true", help="write paths.SPURIOUS_CONTROLS[group]/ for the studies' group")
    ap.add_argument("--tune", action="store_true", help="run the studies' tuning (tune.py --out-json)")
    ap.add_argument("--job", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, help=argparse.SUPPRESS)  # read by runctx from argv
    args = ap.parse_args()
    root = checked_root(args.root)
    if args.job:
        study, cell, seed = args.job.split(":")
        run_job(root, (study, cell, int(seed)))
        return 0
    if args.aggregate:
        return aggregate(root, args.studies)
    if args.tune:
        return tune_cells(root, args)
    pending = plan(root, args)
    if not args.execute:
        print(f"dry run: {len(pending)} jobs. Pass --execute to start them.")
        return 0
    return run_pool(root, pending, lambda job, env: run_subprocess(root, job, env), args.jobs)


if __name__ == "__main__":
    sys.exit(main())
