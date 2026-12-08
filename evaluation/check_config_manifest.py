"""Each tree's config.py must match its tuning manifest; LEGACY_ROUNDED four-digit roundings are notes. Stdlib only.

    python evaluation/check_config_manifest.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import read_csv
from clea.paths import BIOS_AGG, ROOT, SPURIOUS_AGG

REL_TOL = 5e-4

# tree -> (its config.py, its tuning manifest)
TREES = {
    "spurious": (ROOT / "clea" / "spurious" / "config.py", SPURIOUS_AGG / "tuning_summary.csv"),
    "bios": (ROOT / "clea" / "bios" / "config.py", BIOS_AGG / "tuning_summary.csv"),
}

# Duplicated from each tune.py's STUDIES so this check needs no torch.
MAPPINGS = {
    "spurious": {
        "GroupDRO": {"DRO_ETA": "eta", "DRO_ADJ": "adj"},
        "DER++": {"DERPP_ALPHA": "alpha", "DERPP_BETA": "beta"},
        "FAIRL": {"FAIRL_LAMBDA": "lam", "FAIRL_EPS": "eps", "FAIRL_ADV_DIM": "adv_dim"},
        "FSW": {"FSW_ALPHA": "alpha", "FSW_LAMBDA": "lmbd", "FSW_TAU": "tau"},
        "FAIR-GEM": {"FAIRGEM_ALPHA": "alpha", "FAIRGEM_BETA": "beta"},
        "Fair-DER++": {"FAIRDERPP_ALPHA": "alpha", "FAIRDERPP_BETA": "beta",
                       "FAIRDERPP_EPS_ALPHA": "eps_alpha",
                       "FAIRDERPP_EPS_BETA": "eps_beta"},
        "FAIR-GEM-SGD": {"FAIRGEM_SGD_LR": "lr"},
        "Fair-DER++-SGD": {"FAIRDERPP_SGD_LR": "lr"},
    },
    "bios": {
        "Joint Retrain": {"JOINT_BERT_LR": "bert_lr"},
        "Fine-tune": {"FINETUNE_BERT_LR": "bert_lr"},
        "A-GEM": {"AGEM_BERT_LR": "bert_lr"},
        "GroupDRO": {"DRO_ETA": "eta", "DRO_ADJ": "adj",
                     "GROUPDRO_BERT_LR": "bert_lr"},
        "DER++": {"DERPP_ALPHA": "alpha", "DERPP_BETA": "beta",
                  "DERPP_BERT_LR": "bert_lr"},
        "FaIRL": {"FAIRL_LAMBDA": "lam", "FAIRL_EPS": "eps", "FAIRL_ADV_DIM": "adv_dim",
                  "FAIRL_BERT_LR": "bert_lr"},
        "FSW": {"FSW_ALPHA": "alpha", "FSW_LAMBDA": "lmbd", "FSW_TAU": "tau",
                "FSW_BERT_LR": "bert_lr"},
        "FAIR-GEM": {"FAIRGEM_ALPHA": "alpha", "FAIRGEM_BETA": "beta",
                     "FAIRGEM_BERT_LR": "bert_lr"},
        "Fair-DER++": {"FAIRDERPP_ALPHA": "alpha", "FAIRDERPP_BETA": "beta",
                       "FAIRDERPP_EPS_ALPHA": "eps_alpha",
                       "FAIRDERPP_EPS_BETA": "eps_beta",
                       "FAIRDERPP_BERT_LR": "bert_lr"},
    },
}

# (tree, config key): stored at four digits; the released results ran with these values.
LEGACY_ROUNDED = {
    ("spurious", "DRO_ETA"),
    ("spurious", "FAIRGEM_SGD_LR"),
    ("spurious", "FAIRDERPP_SGD_LR"),
}


NUMBER_LINE = re.compile(r"^([A-Z][A-Z0-9_]*)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?:#.*)?$", re.M)


def config_values(path: Path) -> dict[str, float]:
    return {m.group(1): float(m.group(2)) for m in NUMBER_LINE.finditer(path.read_text())}


def _study_issues(tree: str, method: str, mapping: dict, row: dict, cfg: dict) -> tuple[list[str], list[str]]:
    """(failures, notes) for one study; a LEGACY_ROUNDED value off by more than REL_TOL is a note."""
    failures, notes = [], []
    if int(row["completed_trials"]) < int(row["trial_budget"]):
        failures.append(f"{method}: {row['completed_trials']}/{row['trial_budget']} trials")
    if int(row["memory_per_task"]) != 800:
        failures.append(f"{method}: memory_per_task={row['memory_per_task']}, expected 800")
    best = json.loads(row["best_params"])
    for key, param in mapping.items():
        wanted = float(best[param])
        rel = abs(cfg[key] - wanted) / max(1e-12, abs(wanted))
        if rel > REL_TOL:
            (notes if (tree, key) in LEGACY_ROUNDED else failures).append(
                f"{method}: config {key}={cfg[key]!r} vs manifest {wanted!r} (rel {rel:.1e})")
    return failures, notes


def check(tree: str, cfg: dict | None = None) -> tuple[list[str], list[str]]:
    """(failures, notes) for one tree; cfg defaults to config.py's literal values (gpu_preflight passes runtime ones)."""
    config, summary = TREES[tree]
    cfg = config_values(config) if cfg is None else cfg
    rows = {r["method"]: r for r in read_csv(summary)}
    issues = [_study_issues(tree, method, mapping, rows[method], cfg) for method, mapping in MAPPINGS[tree].items()]
    return [f for fs, _ in issues for f in fs], [n for _, ns in issues for n in ns]


def main() -> int:
    bad = False
    for tree in TREES:
        failures, notes = check(tree)
        status = "FAIL" if failures else "ok  "
        print(f"[{status}] {tree}: {len(MAPPINGS[tree])} studies checked")
        for n in notes:
            print(f"       note: {n}")
        for f in failures:
            print(f"       FAIL: {f}")
        bad |= bool(failures)
    if not bad:
        print("config.py agrees with the tuning manifest in both trees "
              "(known legacy roundings reported as notes).")
    return int(bad)


if __name__ == "__main__":
    raise SystemExit(main())
