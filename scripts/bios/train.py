"""train.py — train every Bias in Bios method across the tasks and save results.npz (auto-resumes).
    python scripts/bios/train.py [--fresh] [--seed N] [--methods fsw,agem]
    python scripts/bios/train.py --reeval   # results_test.npz, the final-row view of results.npz
"""

import os
import sys
from functools import partial

import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clea.bios.metrics import (group_loss_disparity, conditional_group_loss_disparity,
                     task_accuracy, accuracy_parity_gap, demographic_parity_gap,
                     equalized_odds_gap, worst_group_balanced_accuracy,
                     summarize,
                     SUMMARY_HEADER, per_group_accuracy, tpr_gap_rms)
from clea.bios.baselines_neural import JointRetrain, Finetune, AGEM, DERpp
from clea.bios.baselines_fairness import GroupDRO
from clea.bios.baselines_fairl import FaIRL
from clea.bios.fairgem import FAIRGEM
from clea.bios.fairderpp import FairDERpp
from clea.bios.fsw import FSW
from clea.bios.model import predict_and_ce
from clea.bios import factory
from clea.bios import config
from clea.bios import runctx
from clea.training import final_row, time_now
from clea.bios.config import DEVICE, BIOS_STEP_SIZE, MLP_EPOCHS, N_CLASSES

# --seed N seeds the RNGs, varies the train/val split (not test; see runctx) and writes runs/seedN/; default cfg.SEED in ./.
SEED_ARG  = runctx.parse_seed(sys.argv)
runctx.apply_seed(SEED_ARG)
DATA_SEED = runctx.data_seed(SEED_ARG)
OUT       = runctx.output_dir(SEED_ARG)

METHODS = ["joint_retrain", "finetune", "agem", "derpp", "group_dro", "fairl", "fsw", "fair_gem", "fair_derpp"]
N_TASKS = (N_CLASSES + BIOS_STEP_SIZE - 1) // BIOS_STEP_SIZE
CHECKPOINT_PATH = os.path.join(OUT, "checkpoint.pt")
RESULTS_PATH = os.path.join(OUT, "results.npz")
RESULTS_GROUPS_PATH = os.path.join(OUT, "results_groups.npy")
RESULTS_TEST_PATH = os.path.join(OUT, "results_test.npz")
RESULTS_TEST_GROUPS_PATH = os.path.join(OUT, "results_test_groups.npy")
PROJ_STATS_PATH = os.path.join(OUT, "results_proj_stats.npy")

# Methods with an episodic memory, checkpointed as '<m>_memory'; FaIRL keeps none.
REPLAY_METHODS = ("agem", "derpp", "fsw", "fair_gem", "fair_derpp")
# GROUP_BLIND: train_task(X, y, ...) without the sensitive attribute; NO_MEMORY: no remember().
GROUP_BLIND = ("joint_retrain", "finetune")
NO_MEMORY = ("joint_retrain", "finetune", "group_dro")
# Each method's class and the config attribute holding its BERT learning rate.
METHOD_SPECS = {
    "joint_retrain": (JointRetrain, "JOINT_BERT_LR"),
    "finetune":      (Finetune, "FINETUNE_BERT_LR"),
    "agem":          (AGEM, "AGEM_BERT_LR"),
    "derpp":         (DERpp, "DERPP_BERT_LR"),
    "group_dro":     (GroupDRO, "GROUPDRO_BERT_LR"),
    "fairl":         (FaIRL, "FAIRL_BERT_LR"),
    "fsw":           (FSW, "FSW_BERT_LR"),
    "fair_gem":      (partial(FAIRGEM, use_topk_dro=False, use_disparity=True, dynamic_eps=True),
                      "FAIRGEM_BERT_LR"),
    "fair_derpp":    (FairDERpp, "FAIRDERPP_BERT_LR"),
}
# Result matrices: res[metric][method] is (trained through task t, tested on task e).
METRICS = ("acc", "bal_acc", "eo", "dp", "tpr", "acc_parity", "worst_group", "loss_gap", "loss_gap_cond")


def _collect_state(objs):
    """Each method's weights ('<m>_model') and memory, None for an unselected method."""
    state = {f"{m}_model": obj.model.state_dict() if obj else None for m, obj in objs.items()}
    state |= {f"{m}_memory": objs[m].memory if objs[m] else None for m in REPLAY_METHODS}
    if objs["fairl"] is not None:
        state["fairl_exemplars"] = objs["fairl"]._exemplars
    if objs["joint_retrain"] is not None:
        state["joint_retrain_data"] = (objs["joint_retrain"].all_X, objs["joint_retrain"].all_y)
    return state


def _restore_state(state, objs):
    """Load checkpoint state into objs (a None object, or a method the checkpoint lacks, is skipped)."""
    for name, obj in objs.items():
        if obj is None or state.get(f"{name}_model") is None:
            continue
        obj.model.load_state_dict(state[f"{name}_model"])
        if name in REPLAY_METHODS:
            obj.memory = state[f"{name}_memory"]
        if name == "fairl":
            obj._exemplars = state["fairl_exemplars"]
        if name == "joint_retrain":
            obj.all_X, obj.all_y = state["joint_retrain_data"]


def _save_checkpoint(last_completed, in_progress, done, res, proj_stats_log, objs):
    """Write checkpoint.pt: the results so far and every method's state. Mid-task,
    in_progress is the task being trained and done the methods already through it."""
    torch.save({
        'last_completed_task': last_completed,
        'in_progress_task':    in_progress,
        'in_progress_done':    done,
        **res,
        'proj_stats_log': proj_stats_log,
        'state':   _collect_state(objs),
    }, CHECKPOINT_PATH)


def _selected_methods(argv: list[str]) -> tuple[str, ...]:
    """--methods a,b (train.py keys), or all. Unselected methods are never built and their
    matrices stay NaN, so a subset run keeps the full METHODS layout."""
    keys = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--methods"]
    if not keys:
        return tuple(METHODS)
    chosen = keys[-1].split(",")
    unknown = sorted(set(chosen) - set(METHODS))
    if unknown:
        raise SystemExit(f"--methods: unknown method(s) {unknown}; choose from {METHODS}")
    return tuple(m for m in METHODS if m in chosen)


def _build(name, input_dim, bert_mode):
    cls, lr_attr = METHOD_SPECS[name]
    return cls(input_dim, device=DEVICE, bert_mode=bert_mode, bert_lr=getattr(config, lr_attr))


def load_run(**task_kw):
    """(tasks, bert_mode, n_done, {method: object}) for a readout: the run's data split and its checkpoint.

    All nine methods are built first so the global RNG ends where run() leaves it; untrained ones are then
    dropped, so a readout leaves their rows NaN instead of scoring a random init.
    """
    if not os.path.exists(CHECKPOINT_PATH):
        raise SystemExit(f"No checkpoint at {CHECKPOINT_PATH}. Run train.py first.")
    tasks, _ = factory.get_tasks(seed=DATA_SEED, **task_kw)
    bert_mode = factory.is_bert_task(tasks[0])
    ckpt = torch.load(CHECKPOINT_PATH, weights_only=False, map_location="cpu")
    objs = {m: _build(m, tasks[0]["X_train"].shape[1], bert_mode) for m in METHODS}
    _restore_state(ckpt["state"], objs)
    trained = {m: obj for m, obj in objs.items() if ckpt["state"].get(f"{m}_model") is not None}
    return tasks, bert_mode, ckpt["last_completed_task"] + 1, trained


def _nan_results():
    res = {k: {m: np.full((N_TASKS, N_TASKS), np.nan) for m in METHODS} for k in METRICS}
    res['runtime'] = {m: np.full(N_TASKS, np.nan) for m in METHODS}
    return res


def _resume(res, objs, proj_stats_log, tasks):
    """Returns (start task, methods already through it, last completed task, proj_stats_log); --fresh deletes checkpoint.pt."""
    if "--fresh" in sys.argv:
        if os.path.exists(CHECKPOINT_PATH):
            os.remove(CHECKPOINT_PATH)
            print("--fresh: removed existing checkpoint, starting from scratch.")
        return 0, set(), -1, proj_stats_log
    if not os.path.exists(CHECKPOINT_PATH):
        return 0, set(), -1, proj_stats_log

    print(f"Found {CHECKPOINT_PATH} — resuming. (run with --fresh to start over)")
    print("  WARNING: checkpoints hold model weights and memory buffers only — "
          "AdamW moments, LR-scheduler position, and FaIRL's discriminator "
          "restart at the resume point, so a resumed run is not bit-identical "
          "to an uninterrupted one. Prefer --fresh for publication runs.")
    ckpt = torch.load(CHECKPOINT_PATH, weights_only=False)
    res.update({k: ckpt[k] for k in res})
    _restore_state(ckpt['state'], objs)
    proj_stats_log = ckpt['proj_stats_log']
    last_completed = ckpt['last_completed_task']
    # A finished checkpoint resumes at task N_TASKS, past the last one.
    task_name = lambda idx: tasks[idx]["state"] if idx < len(tasks) else "all tasks done"
    if ckpt['in_progress_task'] is None:
        print(f"  Resuming from task {last_completed+2}/{N_TASKS} ({task_name(last_completed + 1)})")
        return last_completed + 1, set(), last_completed, proj_stats_log
    start_task, done = ckpt['in_progress_task'], set(ckpt['in_progress_done'])
    print(f"  Resuming mid-task {start_task+1}/{N_TASKS} ({task_name(start_task)}), "
          f"skipping: {sorted(done)}")
    return start_task, done, last_completed, proj_stats_log


def _seen_classes_after(t_idx):
    """The class-incremental label set after task t_idx."""
    return list(range(min(N_CLASSES, (t_idx + 1) * BIOS_STEP_SIZE)))


def _fit(name, obj, X, y, s, epochs, seen):
    if name in GROUP_BLIND:
        obj.train_task(X, y, epochs=epochs, seen_classes=seen)
    else:
        obj.train_task(X, y, s, epochs=epochs, seen_classes=seen)
    if name not in NO_MEMORY:
        obj.remember(X, y, s)


def _log_diagnostics(name, obj, t_idx, proj_stats_log):
    """Keep FSW's weight summaries or the projection rates in proj_stats_log; returns
    the suffix the training line prints for them."""
    if name == "fsw":
        ws = obj.weight_stats.get(obj.memory.num_tasks() - 1, [])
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


def _train_task(t_idx, task, objs, done, res, last_completed, proj_stats_log, bert_mode):
    """In METHODS order, skipping methods in done, saving progress after each."""
    seen = _seen_classes_after(t_idx)
    epochs = config.BIOS_BERT_EPOCHS if bert_mode else MLP_EPOCHS
    X_tr = task["token_ids_train"] if bert_mode else task["X_train"]
    y_tr, s_tr = task["y_train"], task["s_train"]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for m in METHODS:
        if m in done:
            print(f"  {m:<14} (skipped)")
            continue
        t0 = time_now()
        _fit(m, objs[m], X_tr, y_tr, s_tr, epochs, seen)
        res['runtime'][m][t_idx] = time_now() - t0
        suffix = _log_diagnostics(m, objs[m], t_idx, proj_stats_log)
        print(f"  {m:<14} {res['runtime'][m][t_idx]:.1f}s{suffix}")
        done.append(m)
        # CLFAIR_NO_PROGRESS_SAVE=1 drops mid-task saves (~200 GB of writes per seed, crash resume only); results are unaffected.
        if os.environ.get("CLFAIR_NO_PROGRESS_SAVE") != "1":
            _save_checkpoint(last_completed, t_idx, done, res, proj_stats_log, objs)


def _record(m, obj, cell, et, bert_mode, seen, res, per_group):
    """Write cell (trained through t, tested on e); one eval forward feeds both the argmax metrics and the per-sample CE."""
    Xv = et["token_ids_test"] if bert_mode else et["X_test"]
    yv, sv = et["y_test"], et["s_test"]
    preds, losses = predict_and_ce(obj.model, Xv, yv, DEVICE, seen_classes=seen)
    res['acc'][m][cell]         = task_accuracy(yv, preds)
    res['bal_acc'][m][cell]     = balanced_accuracy_score(yv, preds)
    res['eo'][m][cell]          = equalized_odds_gap(yv, preds, sv)
    res['dp'][m][cell]          = demographic_parity_gap(preds, sv)
    res['tpr'][m][cell]         = tpr_gap_rms(yv, preds, sv)
    res['acc_parity'][m][cell]  = accuracy_parity_gap(yv, preds, sv)
    res['worst_group'][m][cell] = worst_group_balanced_accuracy(yv, preds, sv)
    for g, g_acc in per_group_accuracy(yv, preds, sv, min_group_size=20).items():
        if g not in per_group[m]:
            per_group[m][g] = np.full((N_TASKS, N_TASKS), np.nan)
        per_group[m][g][cell] = g_acc
    res['loss_gap'][m][cell] = group_loss_disparity(losses, sv)
    res['loss_gap_cond'][m][cell] = conditional_group_loss_disparity(losses, yv, sv)


def _evaluate(t_idx, tasks, objs, selected, bert_mode, res, per_group):
    seen = _seen_classes_after(t_idx)
    for e_idx in range(t_idx + 1):
        for m in selected:
            _record(m, objs[m], (t_idx, e_idx), tasks[e_idx], bert_mode, seen, res, per_group)


def _write_results(tasks, res, per_group, proj_stats_log):
    """Write results.npz, results_groups.npy and results_proj_stats.npy, then print the summary."""
    np.savez(RESULTS_PATH, **res, methods=METHODS, states=[t["state"] for t in tasks])
    np.save(RESULTS_GROUPS_PATH, per_group, allow_pickle=True)
    np.save(PROJ_STATS_PATH, proj_stats_log, allow_pickle=True)
    print(f"\nResults saved to {RESULTS_PATH}")
    print(f"\n{'─'*100}")
    print(SUMMARY_HEADER)
    print(f"{'─'*100}")
    for m in METHODS:
        summarize(res['acc'][m], res['bal_acc'][m], res['worst_group'][m], res['tpr'][m],
                  res['eo'][m], res['dp'][m], res['acc_parity'][m], m)


def run():
    """Resumes from checkpoint.pt unless --fresh; after task t, row t of every matrix scores tasks 0..t."""
    print("Loading data...")
    tasks, _ = factory.get_tasks(seed=DATA_SEED)
    bert_mode = factory.is_bert_task(tasks[0])
    input_dim = tasks[0]["X_train"].shape[1]
    res = _nan_results()
    per_group = {m: {} for m in METHODS}
    proj_stats_log = {"fair_gem": {}, "fair_derpp": {}, "fsw": {}}

    selected = _selected_methods(sys.argv)
    # Init: each construction draws from the global RNG and unselected methods are never built,
    # so a subset run is not comparable seed by seed with a full run.
    objs = {m: _build(m, input_dim, bert_mode) if m in selected else None for m in METHODS}
    start_task, resume_done, last_completed, proj_stats_log = _resume(res, objs, proj_stats_log, tasks)

    for t_idx in range(start_task, N_TASKS):
        task = tasks[t_idx]
        print(f"\n{'='*60}\nTask {t_idx+1}/{N_TASKS}: {task['state']}  "
              f"({len(task['X_train']):,} samples)\n{'='*60}")
        done = list((set(resume_done) if t_idx == start_task else set()) | (set(METHODS) - set(selected)))
        _train_task(t_idx, task, objs, done, res, last_completed, proj_stats_log, bert_mode)
        _evaluate(t_idx, tasks, objs, selected, bert_mode, res, per_group)
        _save_checkpoint(t_idx, None, [], res, proj_stats_log, objs)
        print(f"  [checkpoint -> {CHECKPOINT_PATH}  (task {t_idx+1}/{N_TASKS} complete)]")
        last_completed = t_idx
    _write_results(tasks, res, per_group, proj_stats_log)


def reeval():
    """Write results_test.npz as a final-row view of results.npz; it holds no new information, but plots read this name."""
    if not os.path.exists(RESULTS_PATH):
        raise SystemExit(f"No results.npz under {OUT or '.'} — run train.py first.")
    src = np.load(RESULTS_PATH, allow_pickle=True)
    skip = {"methods", "states", "runtime"}
    view = {k: {m: final_row(M) for m, M in src[k].item().items()}
            for k in src.files if k not in skip}
    np.savez(RESULTS_TEST_PATH, methods=src["methods"], states=src["states"], **view)
    groups = np.load(RESULTS_GROUPS_PATH, allow_pickle=True).item()
    gview = {m: {g: final_row(M) for g, M in per_g.items()} for m, per_g in groups.items()}
    np.save(RESULTS_TEST_GROUPS_PATH, gview, allow_pickle=True)
    print(f"Wrote final-row view: {RESULTS_TEST_PATH}")


if __name__ == "__main__":
    if os.environ.get("CLFAIR_SKIP_PRETRAINED") == "1" and "--reeval" not in sys.argv:
        raise SystemExit(
            "CLFAIR_SKIP_PRETRAINED=1 is set. That builds BERT from config with "
            "random weights, which is correct only when a checkpoint is restored "
            "immediately afterwards. Training from it would silently discard the "
            "pretrained initialization. Unset it and rerun.")
    print(f"Run context: {runctx.describe(SEED_ARG)}")
    if "--reeval" in sys.argv:
        reeval()
    else:
        run()
