#!/usr/bin/env python3
"""Does tuning absorb the normalization choice? Each condition is tuned on its own, in its own copy of the code,
since eps_t = min(alpha, beta * L_disp) scales with the disparity loss; writes norm_study.csv.

    python evaluation/norm_study.py --code-dir clea/spurious --python <interp> --trials 20 --seeds 42
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.paths import ROOT, SPURIOUS_AGG, SPURIOUS_DIAG, SPURIOUS_RUNS
from clea.outputs import csv_text, rel, write
from decompose import METRIC_FIELDS, METRICS, merge_seeds

# (id, CLFAIR_NORM, CLFAIR_BN_MODE)
CONDITIONS = [
    ("bn-legacy", "batch", "legacy"),
    ("bn-freeze", "batch", "freeze"),
    ("bn-eval",   "batch", "eval"),
    ("layernorm", "layer", "freeze"),   # mode is inert without running stats
]

# Retune every tunable method per condition; A-GEM has no free hyperparameters at fixed memory.
TUNE_METHODS = "GroupDRO,DER++,FAIRL,FAIR-GEM,Fair-DER++"

TRACKED = ["FAIRGEM_ALPHA", "FAIRGEM_BETA", "FAIRDERPP_ALPHA", "FAIRDERPP_BETA",
           "FAIRDERPP_EPS_ALPHA", "FAIRDERPP_EPS_BETA", "DERPP_ALPHA", "DERPP_BETA",
           "FAIRL_LAMBDA", "FAIRL_EPS", "DRO_ETA", "DRO_ADJ"]


def _read_params(cfg: Path) -> dict[str, float]:
    """{TRACKED key: value} for each tracked constant assigned in config.py at cfg."""
    t = cfg.read_text()
    return {k: float(m.group(1)) for k in TRACKED if (m := re.search(rf"^{k}\s*=\s*([\d.eE+-]+)", t, re.M))}


def _summarize(results: Path, code: Path, py: list[str]) -> dict[str, list[float]]:
    """{method: [BalAcc, Acc-BWT, AccParity, F-BWT]} from one results.npz, in a subprocess so each copy's metrics module is used."""
    script = """
import json, sys
import numpy as np
from clea.spurious.metrics import backward_transfer, fairness_backward_transfer
z = np.load(sys.argv[1], allow_pickle=True)
out = {}
for m in [str(x) for x in z["methods"]]:
    ba, eo = z["bal_acc"].item()[m], z["eo"].item()[m]
    T = ba.shape[0]
    out[m] = [float(np.nanmean(ba[T-1, :T])), backward_transfer(ba),
              float(np.nanmean(eo[T-1, :T])), fairness_backward_transfer(eo)]
print(json.dumps(out))
"""
    r = subprocess.run(py + ["-c", script, str(results)],
                       cwd=code, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"summarize failed:\n{r.stderr[-2000:]}")
    return json.loads(r.stdout)


def _run(py: list[str], args: list[str], work: Path, env: dict, what: str) -> None:
    r = subprocess.run(py + args, cwd=work, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{what} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")


def _run_condition(cid, norm, bn_mode, code, tmp, py, args, threads) -> list[dict]:
    """norm_study.csv rows for one condition: tuned in its own copy of the code, then trained on every seed."""
    work = Path(tmp) / cid
    for part in ("clea", "scripts/spurious"):
        shutil.copytree(code.parents[1] / part, work / part, ignore=shutil.ignore_patterns(
            "runs", "figures", "__pycache__", "*.pt", "*.db", "*.pdf", "*.npz", "*.npy", "*.csv"))
    (work / SPURIOUS_AGG.relative_to(ROOT)).mkdir(parents=True)  # tune.py --write-config writes tuning_summary.csv here
    tune = work / "scripts" / "spurious" / "tune.py"
    tune.write_text(re.sub(r"^N_TRIALS\s*=\s*\d+", f"N_TRIALS = {args.trials}", tune.read_text(), flags=re.M))
    # torch takes every core per process otherwise
    env = {**os.environ, "MPLBACKEND": "Agg", "CLFAIR_NORM": norm, "CLFAIR_BN_MODE": bn_mode,
           "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "TORCH_NUM_THREADS": str(threads)}
    print(f"[{cid}] tuning {TUNE_METHODS} ({args.trials} trials, norm={norm} bn={bn_mode})", flush=True)
    _run(py, ["scripts/spurious/tune.py", "--fresh", "--write-config", "--methods", TUNE_METHODS], work, env,
         f"[{cid}] tuning")
    params = _read_params(work / "clea" / "spurious" / "config.py")
    per_seed = []
    for seed in args.seeds:
        print(f"[{cid}] evaluating seed {seed}", flush=True)
        _run(py, ["scripts/spurious/train.py", "--fresh", "--seed", str(seed)], work, env, f"[{cid}] seed {seed}")
        per_seed.append(_summarize(work / SPURIOUS_RUNS.relative_to(ROOT) / f"seed{seed}" / "results.npz", work, py))
    means, sds = merge_seeds(per_seed)
    return [{"condition": cid, "method": m, "n_seeds": len(args.seeds),
             **{f"{k}_mean": f"{means[m][i]:.4f}" for i, k in enumerate(METRICS)},
             **{f"{k}_std": f"{sds[m][i]:.4f}" for i, k in enumerate(METRICS)}, **params}
            for m in means]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = ap.parse_args()
    code, py, threads = Path(args.code_dir).resolve(), shlex.split(args.python), os.cpu_count() or 4
    with tempfile.TemporaryDirectory(prefix="cl-fairness-normstudy-") as tmp:
        rows = [r for c in CONDITIONS for r in _run_condition(*c, code, tmp, py, args, threads)]
    out_csv = code.parents[1] / SPURIOUS_DIAG.relative_to(ROOT) / "norm_study.csv"
    write({out_csv: csv_text(rows, ["condition", "method", "n_seeds", *METRIC_FIELDS, *TRACKED], "\r\n",
                             extrasaction="ignore")}, overwrite=True)  # tracked as CRLF; substudies.py --run refreshes it
    print(f"Wrote {rel(out_csv)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
