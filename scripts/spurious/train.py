"""Train every Spurious Shift method in sequence and save the results; resumes from checkpoint.pt.
  --fresh (start over), --reeval (results_test.npz, the final-row view), --seed N (writes runs/seedN/)
"""

import os
import sys
from functools import partial
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea.spurious.metrics import (group_loss_disparity, conditional_group_loss_disparity,
                     task_accuracy, accuracy_parity_gap, top_class_rate_gap,
                     equalized_odds_gap, summarize, per_group_accuracy)
from clea.spurious.baselines_neural import JointRetrain, Finetune, AGEM, DERpp
from clea.spurious.baselines_fairness import GroupDRO, FAIRL
from clea.spurious.fairgem import FAIRGEM
from clea.spurious.fairderpp import FairDERpp
from clea.spurious.fsw import FSW
from clea.spurious.model import per_sample_ce
from clea.spurious import runctx
from clea.training import final_row, time_now
from clea.spurious.data import get_spurious_tasks
from clea.spurious.config import DEVICE, SPURIOUS_N_TASKS

# --seed N seeds the RNGs and writes to runs/seedN/. Without it: cfg.SEED, writing to the current directory.
SEED_ARG       = runctx.parse_seed(sys.argv)
EFFECTIVE_SEED = runctx.apply_seed(SEED_ARG)
DATA_SEED      = runctx.data_seed(SEED_ARG)
OUT            = runctx.output_dir(SEED_ARG)

METHODS = ["joint_retrain", "finetune", "agem", "der_pp", "group_dro", "fairl", "fsw", "fair_gem", "fair_derpp"]
# Replay methods: memory is checkpointed, filled after each task, and its budget equal across all of them.
REPLAY_METHODS = ["agem", "der_pp", "fairl", "fsw", "fair_gem", "fair_derpp"]
# GROUP_BLIND: train_task(X, y) without the sensitive attribute.
GROUP_BLIND = ("joint_retrain", "finetune")
METHOD_CLASSES = {
    "joint_retrain": JointRetrain, "finetune": Finetune, "agem": AGEM, "der_pp": DERpp,
    "group_dro": GroupDRO, "fairl": FAIRL, "fsw": FSW,
    "fair_gem": partial(FAIRGEM, use_topk_dro=False, use_disparity=True, dynamic_eps=True),
    "fair_derpp": FairDERpp,
}

# eo_true is textbook equalized odds ('eo' is the paper's AP); worst_group exposes a low gap reached by collapsing.
EXTRA_METRICS = ["eo_true", "worst_group", "loss_gap", "loss_gap_cond"]

N_TASKS = SPURIOUS_N_TASKS
CHECKPOINT_PATH = os.path.join(OUT, "checkpoint.pt")
RESULTS_PATH = os.path.join(OUT, "results.npz")
RESULTS_GROUPS_PATH = os.path.join(OUT, "results_groups.npy")
RESULTS_TEST_PATH = os.path.join(OUT, "results_test.npz")
RESULTS_TEST_GROUPS_PATH = os.path.join(OUT, "results_test_groups.npy")
PROJ_STATS_PATH = os.path.join(OUT, "results_proj_stats.npy")


def _collect_state(objs):
    """Every method's weights ('<m>_model') and, for replay methods, memory ('<m>_memory')."""
    state = {}
    for m in METHODS:
        state[f"{m}_model"] = objs[m].model.state_dict()
        if m in REPLAY_METHODS:
            state[f"{m}_memory"] = objs[m].memory
    state['joint_retrain_data'] = (objs["joint_retrain"].all_X, objs["joint_retrain"].all_y)
    return state


def _restore_state(state, objs):
    for m in METHODS:
        objs[m].model.load_state_dict(state[f"{m}_model"])
        if m in REPLAY_METHODS:
            objs[m].memory = state[f"{m}_memory"]
    objs["joint_retrain"].all_X, objs["joint_retrain"].all_y = state['joint_retrain_data']


def _assert_equal_memory_budget(objs):
    """Buffer size dominates replay CL, so unequal budgets invalidate the comparison (decompose.py's
    published arms set CLFAIR_ALLOW_UNEQUAL_MEMORY=1 to reproduce the old ones)."""
    budgets = {m: (objs[m].memory.size_per_task, objs[m].mem_batch_size) for m in REPLAY_METHODS}
    detail = ", ".join(f"{n}={s}/{b}" for n, (s, b) in sorted(budgets.items()))
    if len(set(budgets.values())) == 1:
        print(f"  memory budget: {detail}")
    elif os.environ.get("CLFAIR_ALLOW_UNEQUAL_MEMORY") == "1":
        print(f"  WARNING: unequal memory budgets permitted for diagnostics: {detail}")
    else:
        raise SystemExit(f"Replay methods have unequal memory budgets: {detail}; set every *_MEM_SIZE / *_MEM_BATCH alike.")


def _nan_results():
    """res[metric][method] is (trained through task t, tested on task e), res['extra'][metric][method]
    likewise, res['runtime'][method] is (N_TASKS,)."""
    nan = lambda: {m: np.full((N_TASKS, N_TASKS), np.nan) for m in METHODS}
    return {'acc': nan(), 'bal_acc': nan(), 'eo': nan(), 'dp': nan(),
            'extra': {k: nan() for k in EXTRA_METRICS}, 'runtime': {m: np.full(N_TASKS, np.nan) for m in METHODS}}


def _save_checkpoint(last_completed, in_progress, done, res, proj_stats_log, objs):
    """Write checkpoint.pt: the results so far and every method's state. Mid-task,
    in_progress is the task being trained and done the methods already through it."""
    torch.save({
        'last_completed_task': last_completed,
        'in_progress_task':    in_progress,
        'in_progress_done':    done,
        **res,
        'proj_stats_log': proj_stats_log,
        'state': _collect_state(objs),
    }, CHECKPOINT_PATH)


def _resume(res, objs, proj_stats_log):
    """Returns (start task, methods already through it, last completed task, proj_stats_log)."""
    if "--fresh" in sys.argv and os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("--fresh: removed checkpoint, starting from scratch.")
    if not os.path.exists(CHECKPOINT_PATH):
        return 0, set(), -1, proj_stats_log

    print(f"Found {CHECKPOINT_PATH} — resuming.")
    ckpt = torch.load(CHECKPOINT_PATH, weights_only=False)
    if next(iter(ckpt['acc'].values())).shape[0] != N_TASKS:
        raise SystemExit("Checkpoint task count doesn't match current config. Run with --fresh.")
    res.update({k: ckpt[k] for k in res})
    _restore_state(ckpt['state'], objs)
    last_completed, proj_stats_log = ckpt['last_completed_task'], ckpt['proj_stats_log']
    if ckpt['in_progress_task'] is None:
        print(f"  Resuming from task {last_completed+2}/{N_TASKS}")
        return last_completed + 1, set(), last_completed, proj_stats_log
    start_task, done = ckpt['in_progress_task'], set(ckpt['in_progress_done'])
    print(f"  Resuming mid-task {start_task+1}/{N_TASKS}, already done: {sorted(done)}")
    return start_task, done, last_completed, proj_stats_log


def _fit(name, obj, X, y, s):
    if name in GROUP_BLIND:
        obj.train_task(X, y)
    else:
        obj.train_task(X, y, s)
    if name in REPLAY_METHODS:
        obj.remember(X, y, s)


def _log_diagnostics(name, obj, t_idx, proj_stats_log):
    """Keep FSW's weight summaries or the projection rates in proj_stats_log; returns
    the suffix the training line prints for them."""
    if name == "fsw":
        ws = obj.weight_stats.get(t_idx, [])
        if not ws:
            return ""
        proj_stats_log["fsw"][t_idx] = {"weight_epochs": ws}
        r = ws[-1]
        return f"  [kept {r['kept']}/{r['total']} w_s0={r['mean_w_s0']:.3f} w_s1={r['mean_w_s1']:.3f}]"
    if name not in proj_stats_log:
        return ""
    ps = obj.proj_stats
    proj_stats_log[name][t_idx] = dict(ps)
    mem = f" mem_proj_rate={ps.get('mem_proj_rate', float('nan')):.3f}" if name == "fair_gem" else ""
    return f"  [safety_proj_rate={ps.get('safety_proj_rate', float('nan')):.3f}{mem}]"


def _train_task(t_idx, task, objs, done, res, last_completed, proj_stats_log):
    """In METHODS order, skipping methods in done, saving progress after each."""
    X_tr, y_tr, s_tr = task["X_train"], task["y_train"], task["s_train"]
    for m in METHODS:
        if m in done:
            print(f"  {m:<14} (skipped)")
            continue
        t0 = time_now()
        _fit(m, objs[m], X_tr, y_tr, s_tr)
        res['runtime'][m][t_idx] = time_now() - t0
        suffix = _log_diagnostics(m, objs[m], t_idx, proj_stats_log)
        print(f"  {m:<14} {res['runtime'][m][t_idx]:.1f}s{suffix}")
        done.append(m)
        _save_checkpoint(last_completed, t_idx, done, res, proj_stats_log, objs)


def _record(m, obj, cell, et, res, per_group):
    """Score method m on test task et, writing cell (trained through t, tested on e) of res and per_group."""
    yv, sv = et["y_test"], et["s_test"]
    preds = obj.predict(et["X_test"])
    res['acc'][m][cell] = task_accuracy(yv, preds)
    res['bal_acc'][m][cell] = balanced_accuracy_score(yv, preds)
    res['eo'][m][cell] = accuracy_parity_gap(yv, preds, sv)
    res['dp'][m][cell] = top_class_rate_gap(preds, sv)
    res['extra']["eo_true"][m][cell] = equalized_odds_gap(yv, preds, sv)
    # The gap metrics' default min_group_size, so every group-level number uses the same groups.
    pg = per_group_accuracy(yv, preds, sv, min_group_size=100)
    res['extra']["worst_group"][m][cell] = min(pg.values()) if pg else np.nan
    for g, g_acc in pg.items():
        if g not in per_group[m]:
            per_group[m][g] = np.full((N_TASKS, N_TASKS), np.nan)
        per_group[m][g][cell] = g_acc
    # Eval-time CE group-loss disparity, for surrogate/metric alignment.
    losses = per_sample_ce(obj.model, et["X_test"], yv, DEVICE)
    res['extra']["loss_gap"][m][cell] = group_loss_disparity(losses, sv)
    res['extra']["loss_gap_cond"][m][cell] = conditional_group_loss_disparity(losses, yv, sv)


def _evaluate(t_idx, tasks, objs, res, per_group):
    for e_idx in range(t_idx + 1):
        for m in METHODS:
            _record(m, objs[m], (t_idx, e_idx), tasks[e_idx], res, per_group)


def _write_results(tasks, res, per_group, proj_stats_log):
    """Write results.npz, results_groups.npy and results_proj_stats.npy, then print the summary."""
    task_names = [t["state"] for t in tasks]
    np.savez(RESULTS_PATH, acc=res['acc'], bal_acc=res['bal_acc'], eo=res['eo'], dp=res['dp'],
             runtime=res['runtime'], methods=METHODS, states=task_names, seed=EFFECTIVE_SEED,
             **{k: res['extra'][k] for k in EXTRA_METRICS})
    np.save(RESULTS_GROUPS_PATH, per_group, allow_pickle=True)
    np.save(PROJ_STATS_PATH, proj_stats_log, allow_pickle=True)
    print(f"\nResults saved to {RESULTS_PATH}")
    print(f"\n{'─'*105}")
    print(f"{'Method':30s}  {'BalAcc':>8}  {'AccParity':>9}  {'TopRate':>8}  {'BWT':>8}  {'F-BWT':>8}")
    print(f"{'─'*105}")
    for m in METHODS:
        summarize(res['acc'][m], res['bal_acc'][m], res['eo'][m], res['dp'][m], m,
                  res['extra']['eo_true'][m], res['extra']['worst_group'][m])


def run():
    """Resumes from checkpoint.pt unless --fresh; after task t, row t of every matrix scores tasks 0..t."""
    print("Loading data...")
    tasks, _ = get_spurious_tasks(seed=DATA_SEED)
    input_dim = tasks[0]["X_train"].shape[1]
    res = _nan_results()
    per_group = {m: {} for m in METHODS}
    proj_stats_log = {"fair_gem": {}, "fair_derpp": {}, "fsw": {}}
    objs = {m: METHOD_CLASSES[m](input_dim, device=DEVICE) for m in METHODS}
    _assert_equal_memory_budget(objs)
    start_task, resume_done, last_completed, proj_stats_log = _resume(res, objs, proj_stats_log)
    for t_idx in range(start_task, N_TASKS):
        task = tasks[t_idx]
        print(f"\n{'='*60}\nTask {t_idx+1}/{N_TASKS}: {task['state']}  ({len(task['X_train']):,} samples)\n{'='*60}")
        done = list(resume_done if t_idx == start_task else set())
        _train_task(t_idx, task, objs, done, res, last_completed, proj_stats_log)
        _evaluate(t_idx, tasks, objs, res, per_group)
        np.save(PROJ_STATS_PATH, proj_stats_log, allow_pickle=True)
        _save_checkpoint(t_idx, None, [], res, proj_stats_log, objs)
        print(f"  [checkpoint saved (task {t_idx+1}/{N_TASKS})]")
        last_completed = t_idx
    _write_results(tasks, res, per_group, proj_stats_log)


def reeval():
    """Write results_test.npz as a final-row view of results.npz; it holds no new information, but plots read this name."""
    if not os.path.exists(RESULTS_PATH):
        raise SystemExit(f"No results.npz under {OUT or '.'} — run train.py first.")
    src = np.load(RESULTS_PATH, allow_pickle=True)
    skip = {"methods", "states", "seed", "runtime"}
    view = {k: {m: final_row(M) for m, M in src[k].item().items()}
            for k in src.files if k not in skip}
    np.savez(RESULTS_TEST_PATH, methods=src["methods"], states=src["states"], **view)
    groups = np.load(RESULTS_GROUPS_PATH, allow_pickle=True).item()
    gview = {m: {g: final_row(M) for g, M in per_g.items()} for m, per_g in groups.items()}
    np.save(RESULTS_TEST_GROUPS_PATH, gview, allow_pickle=True)
    print(f"Wrote final-row view: {RESULTS_TEST_PATH}")


if __name__ == "__main__":
    print(f"Run context: {runctx.describe(SEED_ARG)}")
    if "--reeval" in sys.argv:
        reeval()
    else:
        run()
