"""tune.py — Optuna selection for every Bias in Bios method; objective bal_acc - EO_PENALTY * AP on validation.
    python scripts/bios/tune.py [--methods FaIRL,FAIR-GEM] [--fresh] --write-config   # released: into config.py
    python scripts/bios/tune.py --methods FSW --fair-metric eo --out-json fsw.json      # read via CLFAIR_TUNED
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
import numpy as np
import torch

from sklearn.metrics import recall_score

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea.tuning import make_callback, n_complete
from clea.bios.metrics import accuracy_parity_gap, equalized_odds_gap
from clea.bios.baselines_neural import JointRetrain, Finetune, DERpp, AGEM
from clea.bios.baselines_fairl import FaIRL
from clea.bios.baselines_fairness import GroupDRO
from clea.bios.fairgem import FAIRGEM
from clea.bios.fsw import FSW
from clea.bios.fairderpp import FairDERpp
from clea.safety import validate_disparity_mode
from clea.bios import factory
from clea.bios.config import (DEVICE, SEED, MLP_EPOCHS, BIOS_BERT_LR,
                    BIOS_BERT_EPOCHS, BIOS_STEP_SIZE, N_CLASSES,
                    MEMORY_SIZE_PER_TASK)

BENCHMARK           = "bios"
# Tuning scope: all tasks, so selection sees the data-starved tail where forgetting happens.
N_TUNE_TASKS        = 5
N_TUNE_SAMPLES      = 20_000   # max samples/task for non-BERT tuning runs
# ~78 steps/task at batch 256 x 2 epochs: close to tasks 1-4's real budget, which bert_lr is sensitive to.
BERT_N_TUNE_SAMPLES = 10_000  # uniform selection budget across all 9 studies; recorded per-row in tuning_summary.csv
CONFIG_PATH    = str(paths.ROOT / "clea" / "bios" / "config.py")
DB_PATH        = str(paths.BIOS / "tune.db")
SUMMARY_PATH   = str(paths.BIOS_AGG / "tuning_summary.csv")
EO_PENALTY     = 0.75        # the released weight; --fair-weight overrides it for one run
RELEASED_OBJECTIVE = ("ap", 0.75)  # the only objective allowed to write config.py
FAIR_METRICS   = {"ap": accuracy_parity_gap, "eo": equalized_odds_gap}
FAIR_METRIC    = "ap"

# Bump when the protocol changes, so studies from an older protocol are never resumed.
TUNE_VERSION   = "v6-bios-bert"
N_TRIALS = 20

torch.manual_seed(SEED)
np.random.seed(SEED)


# In BERT mode tasks carry token_ids_* [n, T] instead of float embeddings X_*.
_BERT_MODE = False


def _disparity_mode() -> str:
    return validate_disparity_mode(os.environ.get("CLFAIR_DISPARITY_MODE", "unconditional"))


def _subsample(task, n):
    X, y, s = task["token_ids_train" if _BERT_MODE else "X_train"], task["y_train"], task["s_train"]
    if len(X) > n:
        idx = np.random.RandomState(SEED).choice(len(X), n, replace=False)
        return X[idx], y[idx], s[idx]
    return X, y, s


def _patch_bert_lr(model, bert_lr: float):
    if hasattr(model, "optimizer") and len(model.optimizer.param_groups) > 1:
        model.optimizer.param_groups[0]["lr"] = bert_lr  # two-group AdamW: group 0 is BERT
    elif hasattr(model, "opt_enc") and hasattr(model, "encoder") and hasattr(model.encoder, "bert"):
        model.opt_enc.param_groups[0]["lr"] = bert_lr  # FaIRL: BERT lives in the encoder optimizer


def _seen_classes_after(n_tasks_seen: int) -> list[int]:
    return list(range(min(N_CLASSES, n_tasks_seen * BIOS_STEP_SIZE)))


def _train_sequence(model, tasks, with_groups=True, remember=True) -> list[int]:
    """Train on each task in order at the tuning budget (train.py's epochs); returns the final seen classes."""
    n = BERT_N_TUNE_SAMPLES if _BERT_MODE else N_TUNE_SAMPLES
    epochs = BIOS_BERT_EPOCHS if _BERT_MODE else MLP_EPOCHS
    for k, task in enumerate(tasks):
        X, y, s = _subsample(task, n)
        seen = _seen_classes_after(k + 1)
        if with_groups:
            model.train_task(X, y, s, epochs=epochs, seen_classes=seen)
        else:
            model.train_task(X, y, epochs=epochs, seen_classes=seen)
        if remember:
            model.remember(X, y, s)
    return seen


def _task_score(task, predict_fn):
    """bal_acc - EO_PENALTY * fairness gap on one task's validation split."""
    Xv, yv, sv = task["token_ids_val" if _BERT_MODE else "X_val"], task["y_val"], task["s_val"]
    preds = predict_fn(Xv)
    # Balanced accuracy over this task's classes, as in metrics.py; the shared 25-way head may predict others.
    bal = float(recall_score(yv, preds, labels=np.unique(yv), average="macro", zero_division=0))
    fair = float(FAIR_METRICS[FAIR_METRIC](yv, preds, sv))
    if not np.isfinite(fair):
        # Optuna would record a NaN as a failed trial and silently select among the rest.
        raise RuntimeError(f"{FAIR_METRIC} gap undefined on val (n={len(yv)})")
    return bal - EO_PENALTY * fair


def _fit_score(model, tasks, **train_kw) -> float:
    """Mean validation score over every task after training on all of them in order."""
    seen = _train_sequence(model, tasks, **train_kw)
    return float(np.mean([_task_score(t, lambda X: model.predict(X, seen_classes=seen)) for t in tasks]))


def _bert_lr(trial):
    return trial.suggest_float("bert_lr", 5e-6, 5e-5, log=True) if _BERT_MODE else BIOS_BERT_LR


def _input_dim(tasks):
    return tasks[0]["X_train"].shape[1]


def _tune_joint_retrain(trial, tasks):
    bert_lr = trial.suggest_float("bert_lr", 5e-6, 5e-5, log=True)
    model = JointRetrain(_input_dim(tasks), device=DEVICE, bert_mode=_BERT_MODE, bert_lr=bert_lr)
    return _fit_score(model, tasks, with_groups=False, remember=False)


def _tune_finetune(trial, tasks):
    bert_lr = trial.suggest_float("bert_lr", 5e-6, 5e-5, log=True)
    model = Finetune(_input_dim(tasks), device=DEVICE, bert_mode=_BERT_MODE, bert_lr=bert_lr)
    return _fit_score(model, tasks, with_groups=False, remember=False)


def _tune_group_dro(trial, tasks):
    eta = trial.suggest_float("eta", 1e-3, 0.05, log=True)
    adj = trial.suggest_float("adj", 0.0, 3.0)
    bert_lr = _bert_lr(trial)
    model = GroupDRO(_input_dim(tasks), eta=eta, adj=adj, device=DEVICE, bert_mode=_BERT_MODE)
    _patch_bert_lr(model, bert_lr)
    return _fit_score(model, tasks, remember=False)


def _tune_derpp(trial, tasks):
    alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
    beta = trial.suggest_float("beta", 0.1, 2.0, log=True)
    bert_lr = _bert_lr(trial)
    model = DERpp(_input_dim(tasks), device=DEVICE, alpha=alpha, beta=beta, bert_mode=_BERT_MODE)
    _patch_bert_lr(model, bert_lr)
    return _fit_score(model, tasks)


def _tune_agem(trial, tasks):
    bert_lr = _bert_lr(trial)
    model = AGEM(_input_dim(tasks), device=DEVICE, bert_mode=_BERT_MODE)
    _patch_bert_lr(model, bert_lr)
    return _fit_score(model, tasks)


def _tune_fairl(trial, tasks):
    lam = trial.suggest_float("lam", 0.1, 5.0, log=True)
    eps = trial.suggest_float("eps", 0.1, 2.0)
    adv_dim = trial.suggest_categorical("adv_dim", [32, 64, 128])
    bert_lr = _bert_lr(trial)
    model = FaIRL(_input_dim(tasks), device=DEVICE, lam=lam, eps=eps, adv_dim=adv_dim, bert_mode=_BERT_MODE)
    _patch_bert_lr(model, bert_lr)
    return _fit_score(model, tasks)


def _tune_fsw(trial, tasks):
    alpha = trial.suggest_float("alpha", 5e-4, 2e-2, log=True)
    lmbd = trial.suggest_float("lmbd", 0.05, 2.0, log=True)
    tau = trial.suggest_float("tau", 0.5, 10.0, log=True)
    bert_lr = _bert_lr(trial)
    model = FSW(_input_dim(tasks), device=DEVICE, alpha=alpha, lmbd=lmbd, tau=tau, bert_mode=_BERT_MODE)
    _patch_bert_lr(model, bert_lr)
    return _fit_score(model, tasks)


def _tune_fairgem(trial, tasks):
    # Scale-invariant: g_safety is L2-normalized before projection, so one range fits full-BERT and head-only.
    alpha = trial.suggest_float("alpha", 0.05, 0.50)
    beta = trial.suggest_float("beta", 0.50, 5.00)
    bert_lr = _bert_lr(trial)
    model = FAIRGEM(_input_dim(tasks), device=DEVICE, bert_mode=_BERT_MODE,
                    use_topk_dro=False, use_disparity=True, dynamic_eps=True, alpha=alpha, beta=beta)
    _patch_bert_lr(model, bert_lr)
    return _fit_score(model, tasks)


def _tune_fairderpp(trial, tasks):
    alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
    beta = trial.suggest_float("beta", 0.1, 2.0, log=True)
    eps_alpha = trial.suggest_float("eps_alpha", 0.05, 0.50)  # projection margins: FAIR-GEM's ranges
    eps_beta = trial.suggest_float("eps_beta", 0.50, 5.00)
    bert_lr = _bert_lr(trial)
    model = FairDERpp(_input_dim(tasks), device=DEVICE, bert_mode=_BERT_MODE, alpha=alpha, beta=beta,
                      eps_alpha=eps_alpha, eps_beta=eps_beta, disparity_mode=_disparity_mode())
    _patch_bert_lr(model, bert_lr)
    return _fit_score(model, tasks)


def _fmt(v) -> str:
    if isinstance(v, int) or (isinstance(v, float) and v == int(v) and abs(v) < 1e9):
        return str(int(v))
    if v == 0.0:
        return "0.0"
    # Full precision: check_config_manifest.py compares config with the manifest at 5e-4 relative tolerance.
    return repr(float(v))


def _update_config(key: str, value) -> None:
    text = Path(CONFIG_PATH).read_text()
    new_text, n = re.subn(rf"^({re.escape(key)}\s*=\s*)[\d.e+\-]+(.*)$", rf"\g<1>{_fmt(value)}\2", text, flags=re.MULTILINE)
    if n == 0:
        raise SystemExit(f"{key!r} not found in config.py")
    Path(CONFIG_PATH).write_text(new_text)
    print(f"  {key} = {_fmt(value)}")


def _write_tuning_summary(row: dict) -> None:
    """Replace this method's row of tuning_summary.csv, keeping rows sorted by method."""
    with open(SUMMARY_PATH, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["method"] != row["method"]]
    with open(SUMMARY_PATH, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(sorted(rows + [row], key=lambda r: r["method"]))


def _write_back(name: str, selection: dict, best: dict, score: float, completed: int) -> None:
    print("  Writing to config.py:")
    for key, value in selection.items():
        _update_config(key, value)
    _write_tuning_summary({
        "benchmark": BENCHMARK,
        "method": name,
        "tune_version": TUNE_VERSION,
        "objective": f"bal_acc - {EO_PENALTY} * accuracy_parity_gap",
        "trial_budget": N_TRIALS,
        "completed_trials": completed,
        "best_score": f"{score:.8g}",
        "best_params": json.dumps(best, sort_keys=True),
        "memory_per_task": MEMORY_SIZE_PER_TASK,
    })


def _run_study(study_name, name, obj_fn, tasks, args, storage_url):
    """Create or resume study_name (deleted first under --fresh) and run its remaining trials up to N_TRIALS."""
    print("─" * 60)
    if args.fresh and study_name in optuna.get_all_study_names(storage=storage_url):
        optuna.delete_study(study_name=study_name, storage=storage_url)
        print(f"  [--fresh] deleted {study_name!r}")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                storage=storage_url, study_name=study_name, load_if_exists=not args.fresh)
    remaining = N_TRIALS - n_complete(study)
    if remaining <= 0:
        print(f"Tuning {name} — already complete ({N_TRIALS - remaining} trials cached)")
    else:
        print(f"Tuning {name} ({remaining} trials remaining of {N_TRIALS})...")
        study.optimize(lambda trial: obj_fn(trial, tasks), n_trials=remaining,
                       show_progress_bar=False, callbacks=[make_callback(name, N_TRIALS)])
    return study


STUDIES = [
    # (display name, objective fn, {CONFIG_KEY: param_name})
    ("Joint Retrain", _tune_joint_retrain, {
        "JOINT_BERT_LR": "bert_lr",
    }),
    ("Fine-tune",   _tune_finetune, {
        "FINETUNE_BERT_LR": "bert_lr",
    }),
    ("A-GEM",      _tune_agem, {
        "AGEM_BERT_LR":    "bert_lr",
    }),
    ("GroupDRO",   _tune_group_dro, {
        "DRO_ETA":          "eta",
        "DRO_ADJ":          "adj",
        "GROUPDRO_BERT_LR": "bert_lr",   # written only when _BERT_MODE=True; per-method LR
    }),
    ("DER++",      _tune_derpp, {
        "DERPP_ALPHA":     "alpha",
        "DERPP_BETA":      "beta",
        "DERPP_BERT_LR":   "bert_lr",
    }),
    ("FaIRL",      _tune_fairl, {
        "FAIRL_LAMBDA":  "lam",
        "FAIRL_EPS":     "eps",
        "FAIRL_ADV_DIM": "adv_dim",
        "FAIRL_BERT_LR": "bert_lr",
    }),
    ("FSW",        _tune_fsw, {
        "FSW_ALPHA":   "alpha",
        "FSW_LAMBDA":  "lmbd",
        "FSW_TAU":     "tau",
        "FSW_BERT_LR": "bert_lr",
    }),
    ("FAIR-GEM",   _tune_fairgem, {
        "FAIRGEM_ALPHA":   "alpha",
        "FAIRGEM_BETA":    "beta",
        "FAIRGEM_BERT_LR": "bert_lr",
    }),
    ("Fair-DER++", _tune_fairderpp, {
        "FAIRDERPP_ALPHA":     "alpha",
        "FAIRDERPP_BETA":      "beta",
        "FAIRDERPP_EPS_ALPHA": "eps_alpha",
        "FAIRDERPP_EPS_BETA":  "eps_beta",
        "FAIRDERPP_BERT_LR":   "bert_lr",
    }),
]


def _parse_tune_args(argv):
    """Command line -> options. An unknown flag is an error, so a typo can't fall back to a default."""
    names = [s[0] for s in STUDIES]
    ap = argparse.ArgumentParser(prog="tune.py", description="Optuna selection on the validation split.")
    ap.add_argument("--methods", default="all", help=f"comma-separated study names, or all: {names}")
    ap.add_argument("--fresh", action="store_true", help="delete this objective's cached studies first")
    ap.add_argument("--fair-metric", choices=sorted(FAIR_METRICS), default=FAIR_METRIC,
                    help="the gap the objective subtracts (default: ap, the released one)")
    ap.add_argument("--fair-weight", type=float, default=EO_PENALTY, help="its weight (default: 0.75)")
    ap.add_argument("--db", default=DB_PATH, help="Optuna sqlite file (default: tune.db in the suite's results)")
    ap.add_argument("--out-json", help="write the selected config values here, for CLFAIR_TUNED")
    ap.add_argument("--write-config", action="store_true",
                    help="write the selection into config.py and tuning_summary.csv (the released workflow)")
    args = ap.parse_args(argv[1:])
    chosen = None if args.methods == "all" else args.methods.split(",")
    unknown = sorted(set(chosen or ()) - set(names))
    if unknown:
        raise SystemExit(f"Unknown study name(s): {unknown}\nValid names: {names}")
    if not (args.out_json or args.write_config):
        raise SystemExit("choose where the selection goes: --write-config (config.py) or --out-json PATH")
    if args.write_config and (args.fair_metric, args.fair_weight) != RELEASED_OBJECTIVE:
        raise SystemExit("--write-config is only for the released objective; use --out-json for another")
    args.methods = chosen
    return args


def _tune_study(name, obj_fn, key_map, tasks, args, storage_url, objective_tag):
    """One method's TPE study; returns the config.py values its best trial selects, written back under --write-config."""
    # Conditional-surrogate pilots get their own study and never write back; config.py stays unconditional.
    cond = _disparity_mode() == "conditional"
    study = _run_study(f"{name}_{TUNE_VERSION}{objective_tag}" + ("_cond" if cond else ""),
                       name, obj_fn, tasks, args, storage_url)
    best = study.best_params
    if cond:
        print(f"  [conditional pilot] best={study.best_value:.4f} params={best} — NOT written to config.py or the manifest")
        return {}
    print(f"  Best score : {study.best_value:.4f}\n  Best params: {best}")
    # bert_lr is tuned only in BERT mode, so it is absent from best otherwise.
    selection = {key: best[param] for key, param in key_map.items() if param in best}
    if args.write_config:
        _write_back(name, selection, best, study.best_value, n_complete(study))
    print()
    return selection


def run():
    global _BERT_MODE, FAIR_METRIC, EO_PENALTY
    args = _parse_tune_args(sys.argv)
    FAIR_METRIC, EO_PENALTY = args.fair_metric, args.fair_weight
    if args.out_json and Path(args.out_json).exists():
        raise SystemExit(f"{args.out_json} exists; a selection is written once")
    # Another objective gets its own study names, so it never resumes trials scored under the released one.
    objective_tag = "" if (FAIR_METRIC, EO_PENALTY) == RELEASED_OBJECTIVE else f"_{FAIR_METRIC}{EO_PENALTY:g}"

    active_studies = (
        STUDIES if args.methods is None
        else [s for s in STUDIES if s[0] in args.methods]
    )

    print("Loading tune data...")
    tasks, _ = factory.get_tasks()
    tasks = tasks[:N_TUNE_TASKS]

    _BERT_MODE = factory.is_bert_task(tasks[0])
    n_samples  = BERT_N_TUNE_SAMPLES if _BERT_MODE else N_TUNE_SAMPLES

    print(f"  Tasks ({len(tasks)}): {[t['state'] for t in tasks]}")
    print(f"  BERT mode    : {_BERT_MODE}")
    print(f"  Subsampling to {n_samples:,} samples/task")
    print(f"  Tune version : {TUNE_VERSION}")
    print(f"  Objective    : bal - {EO_PENALTY} * {FAIR_METRIC} gap  (identical for every method)")
    print(f"  Trials       : {N_TRIALS} per study")
    if args.methods is not None:
        print(f"  Studies selected : {args.methods}")
    print()

    storage_url = f"sqlite:///{args.db}"
    selected = {}
    for study_spec in active_studies:
        selected.update(_tune_study(*study_spec, tasks, args, storage_url, objective_tag))

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(selected, indent=1, sort_keys=True) + "\n")
        print(f"Selection written to {args.out_json}; train with CLFAIR_TUNED={args.out_json}")
    if args.write_config:
        print("Done. Run:  python scripts/bios/train.py --fresh")


if __name__ == "__main__":
    run()
