"""Optuna helpers both suites' tune.py share."""

import optuna


def make_callback(name, n_total):
    def callback(study, trial):
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return
        print(f"  [{name:10s} {n_complete(study):2d}/{n_total}]  score={trial.value:.4f}  best={study.best_value:.4f}")
    return callback


def n_complete(study):
    return sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
