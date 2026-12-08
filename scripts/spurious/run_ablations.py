"""run_ablations.py - train the Spurious Shift ablation variants (Appendix 7.13) into results_ablations.npz.
    python scripts/spurious/run_ablations.py --fresh
"""

import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea.spurious import config as cfg
from clea.spurious import runctx
from clea.spurious.config import DEVICE, SPURIOUS_N_TASKS
from clea.spurious.data import get_spurious_tasks
from clea.spurious.fairderpp import FairDERpp
from clea.spurious.derpp_penalty import DERppPenalty
from clea.spurious.baselines_neural import AGEM, DERpp
from clea.spurious.fairgem import FAIRGEM
from clea.spurious.metrics import accuracy_parity_gap, task_accuracy, top_class_rate_gap


# The order of results_ablations.npz's methods (and so of every ablation table), not construction order.
VARIANTS = [
    "fair_gem_cycles_1", "fair_gem_cycles_3", "fair_gem_cycles_5", "fair_gem_cycles_30",
    "agem_mem200", "agem_mem1600", "fair_gem_mem200", "fair_gem_mem1600",
    "derpp_mem200", "derpp_mem1600", "fair_derpp_mem200", "fair_derpp_mem1600",
    "fair_gem_sgd_proj", "fair_derpp_sgd_proj",
    "fair_gem_static_eps", "fair_gem_avg_grad", "fair_gem_topk_dro", "fair_gem_uniform_memory",
    "fair_gem_alpha_low", "fair_gem_alpha_high", "fair_gem_beta_low", "fair_gem_beta_high",
    "fair_derpp_static_eps", "fair_derpp_avg_grad", "fair_derpp_uniform_memory",
    "fair_derpp_alpha_low", "fair_derpp_alpha_high", "fair_derpp_beta_low", "fair_derpp_beta_high",
    "derpp_loss_penalty",
]

# --seed N, as in train.py, seeds the RNGs and writes to runs/seedN/.
SEED_ARG       = runctx.parse_seed(sys.argv)
EFFECTIVE_SEED = runctx.apply_seed(SEED_ARG)
DATA_SEED      = runctx.data_seed(SEED_ARG)
OUT            = runctx.output_dir(SEED_ARG)

CHECKPOINT_PATH = os.path.join(OUT, "checkpoint_ablations.pt")
RESULTS_PATH = os.path.join(OUT, "results_ablations.npz")
N_TASKS = SPURIOUS_N_TASKS


def _make_variants(input_dim, mean_eps_fairgem, mean_eps_fairderpp):
    """{arm: constructed method}; the static-eps arms use the calibrated mean margins.
    Each constructor draws its init from the global torch RNG, so this literal's order fixes every arm's
    weights; tests/method_smoke.py reads its keys."""
    fg = partial(FAIRGEM, input_dim, device=DEVICE)
    fd = partial(FairDERpp, input_dim, device=DEVICE)

    def uniform_memory(model):
        model.memory.stratified = False
        return model

    return {
        "fair_gem_cycles_1": fg(proj_iters=1),
        "fair_gem_cycles_3": fg(proj_iters=3),
        "fair_gem_cycles_5": fg(proj_iters=5),
        "fair_gem_cycles_30": fg(proj_iters=30),
        "agem_mem200": AGEM(input_dim, device=DEVICE, mem_size=200),
        "fair_gem_mem200": fg(mem_size=200),
        "derpp_mem200": DERpp(input_dim, device=DEVICE, mem_size=200),
        "fair_derpp_mem200": fd(mem_size=200),
        "agem_mem1600": AGEM(input_dim, device=DEVICE, mem_size=1600),
        "fair_gem_mem1600": fg(mem_size=1600),
        "derpp_mem1600": DERpp(input_dim, device=DEVICE, mem_size=1600),
        "fair_derpp_mem1600": fd(mem_size=1600),
        "fair_gem_sgd_proj": fg(opt="sgd", opt_lr=cfg.FAIRGEM_SGD_LR),
        "fair_derpp_sgd_proj": fd(opt="sgd", opt_lr=cfg.FAIRDERPP_SGD_LR),
        "fair_gem_static_eps": fg(dynamic_eps=False, alpha=mean_eps_fairgem),
        "fair_gem_avg_grad": fg(use_disparity=False),
        "fair_gem_topk_dro": fg(use_topk_dro=True),
        "fair_gem_uniform_memory": uniform_memory(fg()),
        "fair_gem_alpha_low": fg(alpha=0.75 * cfg.FAIRGEM_ALPHA),
        "fair_gem_alpha_high": fg(alpha=1.25 * cfg.FAIRGEM_ALPHA),
        "fair_gem_beta_low": fg(beta=0.75 * cfg.FAIRGEM_BETA),
        "fair_gem_beta_high": fg(beta=1.25 * cfg.FAIRGEM_BETA),
        "fair_derpp_static_eps": fd(dynamic_eps=False, eps_alpha=mean_eps_fairderpp),
        "fair_derpp_avg_grad": fd(use_disparity=False),
        "fair_derpp_uniform_memory": uniform_memory(fd()),
        "fair_derpp_alpha_low": fd(eps_alpha=0.75 * cfg.FAIRDERPP_EPS_ALPHA),
        "fair_derpp_alpha_high": fd(eps_alpha=1.25 * cfg.FAIRDERPP_EPS_ALPHA),
        "fair_derpp_beta_low": fd(eps_beta=0.75 * cfg.FAIRDERPP_EPS_BETA),
        "fair_derpp_beta_high": fd(eps_beta=1.25 * cfg.FAIRDERPP_EPS_BETA),
        "derpp_loss_penalty": DERppPenalty(input_dim, device=DEVICE, fairness_weight=cfg.DERPP_FAIR_LAMBDA),
    }


def _state_for(models):
    return {name: {"model": obj.model.state_dict(), "memory": obj.memory} for name, obj in models.items()}


def _restore(models, state):
    for name, obj in models.items():
        obj.model.load_state_dict(state[name]["model"])
        obj.memory = state[name]["memory"]


def _calibrate_eps(tasks, input_dim):
    """(FAIR-GEM, Fair-DER++) static margins: each method's mean dynamic eps_t over one run, averaged over tasks."""
    print("Calibrating mean dynamic eps_t for static-epsilon ablations...")
    methods = (FAIRGEM(input_dim, device=DEVICE), FairDERpp(input_dim, device=DEVICE))
    eps = ([], [])
    for t_idx, task in enumerate(tasks):
        for model, log in zip(methods, eps):
            model.train_task(task["X_train"], task["y_train"], task["s_train"])
            model.remember(task["X_train"], task["y_train"], task["s_train"])
            log.append(model.proj_stats["mean_eps_t"])
        print(f"  task {t_idx + 1}/{len(tasks)} fair_gem={eps[0][-1]:.4f} fair_derpp={eps[1][-1]:.4f}")
    return float(np.mean(eps[0])), float(np.mean(eps[1]))


def _score(name, model, cell, et, res):
    """Write variant name's metrics on test task et into cell (trained through t, tested on e)."""
    yv, sv = et["y_test"], et["s_test"]
    preds = model.predict(et["X_test"])
    res["acc"][name][cell] = task_accuracy(yv, preds)
    res["bal_acc"][name][cell] = balanced_accuracy_score(yv, preds)
    res["eo"][name][cell] = accuracy_parity_gap(yv, preds, sv)
    res["dp"][name][cell] = top_class_rate_gap(preds, sv)


def _train_and_score(t_idx, tasks, models, res):
    """Train every variant on task t_idx, then fill row t_idx of res on tasks 0..t_idx."""
    task = tasks[t_idx]
    print(f"\nTask {t_idx + 1}/{N_TASKS}: {task['state']}")
    for name, model in models.items():
        t0 = time.time()
        model.train_task(task["X_train"], task["y_train"], task["s_train"])
        model.remember(task["X_train"], task["y_train"], task["s_train"])
        print(f"  {name:<24} {time.time() - t0:.1f}s")
    for e_idx in range(t_idx + 1):
        for name, model in models.items():
            _score(name, model, (t_idx, e_idx), tasks[e_idx], res)


def run():
    """Resumes from checkpoint_ablations.pt unless --fresh; res[metric][variant] is (trained through t, tested on e)."""
    for path in (CHECKPOINT_PATH, RESULTS_PATH):
        if "--fresh" in sys.argv and os.path.exists(path):
            os.remove(path)
    if os.path.exists(RESULTS_PATH):
        print(f"{RESULTS_PATH} already exists. Use --fresh to retrain.")
        return

    tasks, _ = get_spurious_tasks(seed=DATA_SEED)
    input_dim = tasks[0]["X_train"].shape[1]
    ckpt = torch.load(CHECKPOINT_PATH, weights_only=False) if os.path.exists(CHECKPOINT_PATH) else None
    if ckpt is None:
        res = {k: {m: np.full((N_TASKS, N_TASKS), np.nan) for m in VARIANTS}
               for k in ("acc", "bal_acc", "eo", "dp")}
        start_task = 0
        eps = _calibrate_eps(tasks, input_dim)
        print(f"Mean dynamic eps_t: fair_gem={eps[0]:.4f}, fair_derpp={eps[1]:.4f}")
    else:
        res = {k: ckpt[k] for k in ("acc", "bal_acc", "eo", "dp")}
        start_task = ckpt["last_completed_task"] + 1
        eps = (ckpt["mean_eps_fairgem"], ckpt["mean_eps_fairderpp"])
        print(f"Resuming ablations from task {start_task + 1}/{N_TASKS}")

    models = _make_variants(input_dim, *eps)
    if ckpt is not None:
        _restore(models, ckpt["state"])

    for t_idx in range(start_task, N_TASKS):
        _train_and_score(t_idx, tasks, models, res)
        torch.save({"last_completed_task": t_idx, "mean_eps_fairgem": eps[0],
                    "mean_eps_fairderpp": eps[1], **res, "state": _state_for(models)},
                   CHECKPOINT_PATH)
    np.savez(RESULTS_PATH, **res, methods=VARIANTS, states=[t["state"] for t in tasks],
             mean_eps_fairgem=eps[0], mean_eps_fairderpp=eps[1])
    print(f"\nSaved {RESULTS_PATH}")


if __name__ == "__main__":
    run()
