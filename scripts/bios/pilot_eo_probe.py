"""pilot_eo_probe.py — validation EO of Fair-DER++ under each disparity mode, for the conditional-surrogate pilot.
One seed, validation only: a decision probe, not a result. Also writes pilot_conditional_trials.csv.
"""

import csv
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea import paths
from clea.bios import factory
import tune
from clea.bios import config
from clea.bios.fairderpp import FairDERpp
from clea.bios.metrics import equalized_odds_gap, accuracy_parity_gap
from sklearn.metrics import balanced_accuracy_score

CONDITIONAL_BEST = dict(alpha=1.7347299696073073, beta=1.4954221394479263,
                        eps_alpha=0.4862916998545396, eps_beta=0.5808284402666883,
                        bert_lr=4.578145047518997e-05)
UNCONDITIONAL_BEST = dict(alpha=config.FAIRDERPP_ALPHA, beta=config.FAIRDERPP_BETA,
                          eps_alpha=config.FAIRDERPP_EPS_ALPHA,
                          eps_beta=config.FAIRDERPP_EPS_BETA,
                          bert_lr=config.FAIRDERPP_BERT_LR)


def run_mode(tasks, mode, params):
    """Train Fair-DER++ under the pilot protocol in one disparity mode; its validation scores."""
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    model = FairDERpp(tune._input_dim(tasks), device=config.DEVICE,
                      alpha=params["alpha"], beta=params["beta"],
                      eps_alpha=params["eps_alpha"], eps_beta=params["eps_beta"],
                      bert_mode=tune._BERT_MODE, disparity_mode=mode)
    tune._patch_bert_lr(model, params["bert_lr"])
    seen = tune._train_sequence(model, tasks)
    bals, aps, eos = [], [], []
    x_key = "token_ids_val" if tune._BERT_MODE else "X_val"
    for task in tasks:
        yv, sv = task["y_val"], task["s_val"]
        preds = model.predict(task[x_key], seen_classes=seen)
        bals.append(balanced_accuracy_score(yv, preds))
        aps.append(accuracy_parity_gap(yv, preds, sv))
        eos.append(equalized_odds_gap(yv, preds, sv))
    bal, ap, eo = map(lambda v: float(np.nanmean(v)), (bals, aps, eos))
    comp = bal - tune.EO_PENALTY * ap
    print(f"{mode:>14}: BalAcc={bal:.4f}  AccParity={ap:.4f}  EO={eo:.4f}  composite={comp:.4f}")
    return dict(mode=mode, bal=bal, acc_parity=ap, eo=eo, composite=comp)


def export_trials():
    """Writes pilot_conditional_trials.csv when the conditional study exists."""
    import optuna
    name, storage = f"Fair-DER++_{tune.TUNE_VERSION}_cond", f"sqlite:///{tune.DB_PATH}"
    if name not in optuna.get_all_study_names(storage=storage):
        print(f"trial export skipped: no study {name!r} in {tune.DB_PATH}")
        return
    st = optuna.load_study(study_name=name, storage=storage)
    with open(paths.BIOS_DIAG / "pilot_conditional_trials.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "state", "value", "params"])
        for t in st.trials:
            w.writerow([t.number, t.state.name, t.value, t.params])
    print(f"wrote pilot_conditional_trials.csv ({len(st.trials)} trials)")


def main():
    tasks, _ = factory.get_tasks()
    tasks = tasks[:tune.N_TUNE_TASKS]
    tune._BERT_MODE = factory.is_bert_task(tasks[0])
    rows = [run_mode(tasks, "unconditional", UNCONDITIONAL_BEST), run_mode(tasks, "conditional", CONDITIONAL_BEST)]
    with open(paths.BIOS_DIAG / "pilot_eo_probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote pilot_eo_probe.csv")
    export_trials()


if __name__ == "__main__":
    main()
