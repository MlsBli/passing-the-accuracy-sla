#!/usr/bin/env python3
"""Attribute a change in Spurious Shift results to each protocol correction, one cumulative arm at a time
(published, +bn, +replay, +clip, +memory, +testset), in a temporary copy of the code; writes decomposition.csv.

    uv run python evaluation/decompose.py --code-dir clea/spurious --python "uv run python" [--seeds 0 1] [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import csv_text, rel, write
from clea.paths import ROOT, SPURIOUS_DIAG, SPURIOUS_RUNS

# Published values, frozen: the live config is retuned, which would change what each arm means.
PUBLISHED_PARAMS = {
    "DERPP_ALPHA": "0.3071", "DERPP_BETA": "1.7255",
    "FAIRL_LAMBDA": "4.9552", "FAIRL_EPS": "1.4162",
    "FAIRL_ADV_DIM": "64", "DRO_ETA": "0.0041", "DRO_ADJ": "1.5743",
    "FAIRGEM_ALPHA": "0.3205", "FAIRGEM_BETA": "3.6863",
    "FAIRDERPP_ALPHA": "0.3071", "FAIRDERPP_BETA": "1.7255",
    "FAIRDERPP_EPS_ALPHA": "0.3794", "FAIRDERPP_EPS_BETA": "3.1940",
}


_PUBLISHED_MEMORY = {
    "MEMORY_SIZE_PER_TASK": "300", "AGEM_MEM_BATCH_SIZE": "256",
    "DERPP_MEM_SIZE": "300", "DERPP_MEM_BATCH": "256",
    "FAIRL_MEM_SIZE": "300", "FAIRL_MEM_BATCH": "256",
    "FAIRGEM_MEM_SIZE": "800", "FAIRGEM_MEM_BATCH": "448",
    "FAIRDERPP_MEM_SIZE": "500", "FAIRDERPP_MEM_BATCH": "320",
}
_EQUAL_MEMORY = {k: "448" if "BATCH" in k else "800" for k in _PUBLISHED_MEMORY}
_PUBLISHED_SPLITS, _CURRENT_SPLITS = {"N_VAL": "500", "N_TEST": "1_000"}, {"N_VAL": "2_000", "N_TEST": "10_000"}

# (label, memory overrides, environment overrides, dataset-size overrides); each arm adds one correction.
ARMS = [
    ("published", _PUBLISHED_MEMORY, {"CLFAIR_BN_MODE": "legacy", "CLFAIR_ALLOW_UNEQUAL_MEMORY": "1",
                                      "CLFAIR_LEGACY_DER_REPLAY": "1", "CLFAIR_LEGACY_GROUPDRO_NO_CLIP": "1"},
     _PUBLISHED_SPLITS),
    ("+bn", _PUBLISHED_MEMORY, {"CLFAIR_ALLOW_UNEQUAL_MEMORY": "1", "CLFAIR_LEGACY_DER_REPLAY": "1",
                                "CLFAIR_LEGACY_GROUPDRO_NO_CLIP": "1"}, _PUBLISHED_SPLITS),
    ("+replay", _PUBLISHED_MEMORY, {"CLFAIR_ALLOW_UNEQUAL_MEMORY": "1", "CLFAIR_LEGACY_GROUPDRO_NO_CLIP": "1"},
     _PUBLISHED_SPLITS),
    ("+clip", _PUBLISHED_MEMORY, {"CLFAIR_ALLOW_UNEQUAL_MEMORY": "1"}, _PUBLISHED_SPLITS),
    ("+memory", _EQUAL_MEMORY, {}, _PUBLISHED_SPLITS),
    ("+testset", _EQUAL_MEMORY, {}, _CURRENT_SPLITS),
]
METRICS = ["BalAcc", "Acc-BWT", "AccParity", "F-BWT"]
METRIC_FIELDS = [f"{k}_{s}" for k in METRICS for s in ("mean", "std")]
LEGACY_ENV = set(ARMS[0][2])  # the published arm sets every legacy switch


def _patch(path: Path, overrides: dict[str, str]) -> None:
    t = path.read_text()
    for key, val in overrides.items():
        t, n = re.subn(rf"^({key}\s*=\s*)[\w.]+", rf"\g<1>{val}", t, flags=re.M)
        if n != 1:
            raise SystemExit(f"{path.name}: expected exactly one {key}=, got {n}")
    path.write_text(t)


def _summarize(results_path: Path) -> dict[str, list[float]]:
    """Read one results.npz into {method: [BalAcc, Acc-BWT, AccParity, F-BWT]}."""
    import numpy as np
    from clea.spurious.metrics import backward_transfer, fairness_backward_transfer

    z = np.load(results_path, allow_pickle=True)
    out = {}
    for m in [str(x) for x in z["methods"]]:
        ba, eo = z["bal_acc"].item()[m], z["eo"].item()[m]
        T = ba.shape[0]
        out[m] = [float(np.nanmean(ba[T - 1, :T])), backward_transfer(ba),
                  float(np.nanmean(eo[T - 1, :T])), fairness_backward_transfer(eo)]
    return out


def _patch_arm(canonical: dict[Path, str], config: Path, data: Path, arm) -> None:
    """Restore config.py and data.py, then apply one arm's published params, memory and dataset sizes."""
    for p, text in canonical.items():
        p.write_text(text)
    _patch(config, {**PUBLISHED_PARAMS, **arm[1]})
    _patch(data, arm[3])
    print(f"validated arm {arm[0]}")


def merge_seeds(seed_results: list[dict]) -> tuple[dict, dict]:
    """Per method, each metric's mean and population sd across seeds."""
    merged, spread = {}, {}
    for m in seed_results[0]:
        vals = [[s[m][i] for s in seed_results] for i in range(len(METRICS))]
        merged[m] = [sum(v) / len(v) for v in vals]
        spread[m] = [(sum((x - merged[m][i]) ** 2 for x in v) / len(v)) ** 0.5 for i, v in enumerate(vals)]
    return merged, spread


def _train(label: str, work: Path, python_cmd: list[str], env: dict, seed: int) -> dict[str, list[float]]:
    out = work / SPURIOUS_RUNS.relative_to(ROOT) / f"seed{seed}"
    shutil.rmtree(out, ignore_errors=True)
    print(f"\n=== arm {label}  seed {seed} ===", flush=True)
    r = subprocess.run([*python_cmd, "scripts/spurious/train.py", "--fresh", "--seed", str(seed)],
                       cwd=work, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"arm {label} seed {seed} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return _summarize(out / "results.npz")


def _arm_rows(arm, work: Path, python_cmd: list[str], seeds: list[int]) -> list[dict]:
    """decomposition.csv rows for one arm; config.py and data.py must already carry its patch."""
    label, _, env_over, _ = arm
    # a diagnostic switch in the caller's shell must not leak into a later arm
    env = {k: v for k, v in os.environ.items() if k not in LEGACY_ENV} | {"MPLBACKEND": "Agg", **env_over}
    merged, spread = merge_seeds([_train(label, work, python_cmd, env, s) for s in seeds])
    return [{"arm": label, "method": m, "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds)),
             **{f"{k}_mean": f"{v[i]:.4f}" for i, k in enumerate(METRICS)},
             **{f"{k}_std": f"{spread[m][i]:.4f}" for i, k in enumerate(METRICS)}}
            for m, v in merged.items()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--dry-run", action="store_true", help="Validate every arm in an isolated copy without training.")
    args = ap.parse_args()
    code = Path(args.code_dir).resolve()
    rows = []
    with tempfile.TemporaryDirectory(prefix="cl-fairness-decompose-") as tmp:
        work = Path(tmp) / "code"
        for part in ("clea", "scripts/spurious"):
            shutil.copytree(code.parents[1] / part, work / part, ignore=shutil.ignore_patterns(
                "runs", "figures", "__pycache__", "*.pt", "*.db", "*.pdf"))
        config, data = work / "clea" / "spurious" / "config.py", work / "clea" / "spurious" / "data.py"
        canonical = {p: p.read_text() for p in (config, data)}
        for arm in ARMS:
            _patch_arm(canonical, config, data, arm)
            rows += [] if args.dry_run else _arm_rows(arm, work, shlex.split(args.python), args.seeds)
    if args.dry_run:
        return 0
    out_csv = code.parents[1] / SPURIOUS_DIAG.relative_to(ROOT) / "decomposition.csv"
    write({out_csv: csv_text(rows, ["arm", "method", "n_seeds", "seeds", *METRIC_FIELDS], "\r\n")}, overwrite=True)
    print(f"Wrote {rel(out_csv)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
