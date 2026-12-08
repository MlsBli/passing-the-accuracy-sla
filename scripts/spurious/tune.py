"""tune.py — Optuna selection for every Spurious Shift method over all 6 tasks; objective bal_acc - EO_PENALTY * AP.
    python scripts/spurious/tune.py --write-config      # released: into config.py and tuning_summary.csv
    python scripts/spurious/tune.py --methods DER++,FSW --fair-weight 0.25 --out-json w.json   # read via CLFAIR_TUNED
"""

import argparse
import csv
import json
import re
from functools import partial
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea.tuning import make_callback, n_complete
from clea.spurious.metrics import accuracy_parity_gap
from clea.spurious.baselines_neural import DERpp
from clea.spurious.baselines_fairness import GroupDRO, FAIRL
from clea.spurious.fairgem import FAIRGEM
from clea.spurious.fairderpp import FairDERpp
from clea.spurious.derpp_penalty import DERppPenalty
from clea.spurious.fsw import FSW
from clea.spurious.data import get_spurious_tasks
from clea.spurious.config import DEVICE, SEED, SPURIOUS_SEED, MEMORY_SIZE_PER_TASK

BENCHMARK      = "spurious"
N_TUNE_SAMPLES = 20_000
CONFIG_PATH    = str(paths.ROOT / "clea" / "spurious" / "config.py")
DB_PATH        = str(paths.SPURIOUS / "tune.db")
SUMMARY_PATH   = str(paths.SPURIOUS_AGG / "tuning_summary.csv")
RELEASED_WEIGHT = 0.75  # the only AP weight allowed to write config.py
EO_PENALTY     = RELEASED_WEIGHT  # --fair-weight overrides it for one run
# Equal trial budget for every method; A-GEM has no study, since with memory fixed and MLP_LR shared it has no free hyperparameter.
N_TRIALS = 15

# Bump when the protocol changes, so studies from an older protocol are never resumed.
TUNE_VERSION = "v8"

torch.manual_seed(SEED)
np.random.seed(SEED)


def _subsample(task, n):
    X, y, s = task["X_train"], task["y_train"], task["s_train"]
    if len(X) > n:
        idx = np.random.RandomState(SEED).choice(len(X), n, replace=False)
        return X[idx], y[idx], s[idx]
    return X, y, s


def _task_score(task, predict_fn):
    yv, sv = task["y_val"], task["s_val"]
    preds = predict_fn(task["X_val"])
    fair = float(accuracy_parity_gap(yv, preds, sv))
    if not np.isfinite(fair):
        # A group under min_group_size must not silently drop the fairness term.
        raise RuntimeError(f"accuracy_parity_gap undefined on val (n={len(yv)}, minority="
                           f"{int(min(np.bincount(sv)))}); increase N_VAL or lower min_group_size")
    return float(balanced_accuracy_score(yv, preds)) - EO_PENALTY * fair


def _fit_score(model, tasks, remember=True):
    """Train over the tune tasks, filling replay memory after each; the mean validation objective."""
    for task in tasks:
        X_tr, y_tr, s_tr = _subsample(task, N_TUNE_SAMPLES)
        model.train_task(X_tr, y_tr, s_tr)
        if remember:
            model.remember(X_tr, y_tr, s_tr)
    return float(np.mean([_task_score(t, model.predict) for t in tasks]))


def _input_dim(tasks):
    return tasks[0]["X_train"].shape[1]


def _tune_group_dro(trial, tasks):
    eta = trial.suggest_float("eta", 1e-3, 0.1, log=True)
    adj = trial.suggest_float("adj", 0.0, 3.0)
    model = GroupDRO(_input_dim(tasks), eta=eta, adj=adj, device=DEVICE)
    return _fit_score(model, tasks, remember=False)


def _tune_derpp(trial, tasks):
    alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
    beta = trial.suggest_float("beta", 0.1, 2.0, log=True)
    model = DERpp(_input_dim(tasks), device=DEVICE, alpha=alpha, beta=beta)
    return _fit_score(model, tasks)


def _tune_derpp_penalty(trial, tasks):
    lam = trial.suggest_float("fairness_weight", 1e-3, 10.0, log=True)
    model = DERppPenalty(_input_dim(tasks), device=DEVICE, fairness_weight=lam)
    return _fit_score(model, tasks)


def _tune_derpp_penalty_joint(trial, tasks):
    """DER++'s replay-weight ranges and DER++-Penalty's penalty range, searched together."""
    alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
    beta = trial.suggest_float("beta", 0.1, 2.0, log=True)
    lam = trial.suggest_float("fairness_weight", 1e-3, 10.0, log=True)
    model = DERppPenalty(_input_dim(tasks), device=DEVICE, alpha=alpha, beta=beta, fairness_weight=lam)
    return _fit_score(model, tasks)


def _tune_fairl(trial, tasks):
    lam = trial.suggest_float("lam", 0.1, 5.0, log=True)
    eps = trial.suggest_float("eps", 0.1, 2.0)
    adv_dim = trial.suggest_categorical("adv_dim", [32, 64, 128])
    model = FAIRL(_input_dim(tasks), device=DEVICE, lam=lam, eps=eps, adv_dim=adv_dim)
    return _fit_score(model, tasks)


def _tune_fsw(trial, tasks):
    alpha = trial.suggest_float("alpha", 5e-4, 2e-2, log=True)
    lmbd = trial.suggest_float("lmbd", 0.05, 2.0, log=True)
    tau = trial.suggest_float("tau", 0.5, 10.0, log=True)
    model = FSW(_input_dim(tasks), device=DEVICE, alpha=alpha, lmbd=lmbd, tau=tau)
    return _fit_score(model, tasks)


def _tune_fairgem(trial, tasks, post_adam=False):
    """FAIR-GEM's margin schedule; post_adam projects AdamW's step instead of the gradient."""
    alpha = trial.suggest_float("alpha", 0.05, 0.50)
    beta = trial.suggest_float("beta", 0.50, 5.00)
    model = FAIRGEM(_input_dim(tasks), device=DEVICE, use_topk_dro=False, use_disparity=True,
                    dynamic_eps=True, alpha=alpha, beta=beta, post_adam=post_adam)
    return _fit_score(model, tasks)


def _tune_fairderpp(trial, tasks, post_adam=False):
    """Fair-DER++'s replay weights and margin schedule; post_adam projects AdamW's step instead."""
    alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
    beta = trial.suggest_float("beta", 0.1, 2.0, log=True)
    eps_alpha = trial.suggest_float("eps_alpha", 0.05, 0.50)
    eps_beta = trial.suggest_float("eps_beta", 0.50, 5.00)
    model = FairDERpp(_input_dim(tasks), device=DEVICE, alpha=alpha, beta=beta,
                      eps_alpha=eps_alpha, eps_beta=eps_beta, post_adam=post_adam)
    return _fit_score(model, tasks)


def _tune_fairgem_sgd(trial, tasks):
    lr = trial.suggest_float("lr", 1e-4, 3e-2, log=True)
    model = FAIRGEM(_input_dim(tasks), device=DEVICE, use_topk_dro=False, use_disparity=True,
                    dynamic_eps=True, opt="sgd", opt_lr=lr)
    return _fit_score(model, tasks)


def _tune_fairderpp_sgd(trial, tasks):
    lr = trial.suggest_float("lr", 1e-4, 3e-2, log=True)
    model = FairDERpp(_input_dim(tasks), device=DEVICE, opt="sgd", opt_lr=lr)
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
    ("GroupDRO", _tune_group_dro, {"DRO_ETA": "eta", "DRO_ADJ": "adj"}),
    ("DER++", _tune_derpp, {"DERPP_ALPHA": "alpha", "DERPP_BETA": "beta"}),
    ("DER++-Penalty", _tune_derpp_penalty,
     {"DERPP_FAIR_LAMBDA": "fairness_weight"}),
    ("FAIRL", _tune_fairl, {"FAIRL_LAMBDA": "lam", "FAIRL_EPS": "eps",
                                          "FAIRL_ADV_DIM": "adv_dim"}),
    ("FAIR-GEM-SGD", _tune_fairgem_sgd, {"FAIRGEM_SGD_LR": "lr"}),
    ("Fair-DER++-SGD", _tune_fairderpp_sgd, {"FAIRDERPP_SGD_LR": "lr"}),
    ("FSW", _tune_fsw, {"FSW_ALPHA": "alpha", "FSW_LAMBDA": "lmbd",
                                          "FSW_TAU": "tau"}),
    ("FAIR-GEM", _tune_fairgem, {"FAIRGEM_ALPHA": "alpha", "FAIRGEM_BETA": "beta"}),
    ("Fair-DER++", _tune_fairderpp, {"FAIRDERPP_ALPHA": "alpha", "FAIRDERPP_BETA": "beta",
                                          "FAIRDERPP_EPS_ALPHA": "eps_alpha", "FAIRDERPP_EPS_BETA": "eps_beta"}),
]
# Control studies: chosen by --methods only, never part of a plain run or the released manifest.
CONTROL_STUDIES = [
    ("DER++-Penalty-joint", _tune_derpp_penalty_joint,
     {"PENALTY_JOINT_ALPHA": "alpha", "PENALTY_JOINT_BETA": "beta", "PENALTY_JOINT_LAMBDA": "fairness_weight"}),
    ("FAIR-GEM-post", partial(_tune_fairgem, post_adam=True),
     {"FAIRGEM_POST_ALPHA": "alpha", "FAIRGEM_POST_BETA": "beta"}),
    ("Fair-DER++-post", partial(_tune_fairderpp, post_adam=True),
     {"FAIRDERPP_POST_ALPHA": "alpha", "FAIRDERPP_POST_BETA": "beta",
      "FAIRDERPP_POST_EPS_ALPHA": "eps_alpha", "FAIRDERPP_POST_EPS_BETA": "eps_beta"}),
]


def _parse_tune_args(argv):
    """Command line -> options; argparse rejects unknown flags, so a typo can't fall back to a default."""
    names = [s[0] for s in STUDIES + CONTROL_STUDIES]
    ap = argparse.ArgumentParser(prog="tune.py", description="Optuna selection on the validation split.")
    ap.add_argument("--methods", default="all", help=f"comma-separated study names, or all: {names}")
    ap.add_argument("--fresh", action="store_true", help="delete this objective's cached studies first")
    ap.add_argument("--fair-weight", type=float, default=RELEASED_WEIGHT, help="the AP weight (default: 0.75)")
    ap.add_argument("--db", default=DB_PATH, help="Optuna sqlite file (default: tune.db in the suite's results)")
    ap.add_argument("--out-json", help="write the selected config values here, for CLFAIR_TUNED")
    ap.add_argument("--write-config", action="store_true",
                    help="write the selection into config.py and tuning_summary.csv (the released workflow)")
    args = ap.parse_args(argv[1:])
    chosen = None if args.methods == "all" else args.methods.split(",")
    unknown = sorted(set(chosen or ()) - set(names))
    if unknown:
        raise SystemExit(f"Unknown study name(s): {unknown}\nValid: {names}")
    control = sorted(set(chosen or ()) & {s[0] for s in CONTROL_STUDIES})
    if args.write_config and control:
        raise SystemExit(f"{control} are control studies: their selection goes to --out-json, never config.py")
    if not (args.out_json or args.write_config):
        raise SystemExit("choose where the selection goes: --write-config (config.py) or --out-json PATH")
    if args.write_config and args.fair_weight != RELEASED_WEIGHT:
        raise SystemExit("--write-config is only for the released objective; use --out-json for another")
    args.methods = chosen
    return args


def _tune_study(name, obj_fn, key_map, tasks, args, storage_url, objective_tag):
    """One method's TPE study; returns the config.py values its best trial selects, written back under --write-config."""
    study = _run_study(f"{name}_{TUNE_VERSION}{objective_tag}", name, obj_fn, tasks, args, storage_url)
    best = study.best_params
    print(f"  Best score : {study.best_value:.4f}\n  Best params: {best}")
    selection = {key: best[param] for key, param in key_map.items()}
    if args.write_config:
        _write_back(name, selection, best, study.best_value, n_complete(study))
    print()
    return selection


def run():
    global EO_PENALTY
    args = _parse_tune_args(sys.argv)
    EO_PENALTY = args.fair_weight
    if args.out_json and Path(args.out_json).exists():
        raise SystemExit(f"{args.out_json} exists; a selection is written once")
    # Another weight gets its own study names, so it never resumes trials scored under the released one.
    objective_tag = "" if EO_PENALTY == RELEASED_WEIGHT else f"_ap{EO_PENALTY:g}"
    active_studies = (STUDIES if args.methods is None
                      else [s for s in STUDIES + CONTROL_STUDIES if s[0] in args.methods])

    tasks, _ = get_spurious_tasks(seed=SPURIOUS_SEED)
    print(f"Tune {TUNE_VERSION}: {len(tasks)} tasks at {N_TUNE_SAMPLES:,} samples, {N_TRIALS} trials per study, "
          f"objective bal - {EO_PENALTY} * AP\n")

    storage_url = f"sqlite:///{args.db}"
    selected = {}
    for study_spec in active_studies:
        selected.update(_tune_study(*study_spec, tasks, args, storage_url, objective_tag))

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(selected, indent=1, sort_keys=True) + "\n")
        print(f"Selection written to {args.out_json}; train with CLFAIR_TUNED={args.out_json}")
    if args.write_config:
        print("Done. Run:  python scripts/spurious/train.py --fresh")


if __name__ == "__main__":
    run()
