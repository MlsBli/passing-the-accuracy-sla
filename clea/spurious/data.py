"""Spurious Shift: six synthetic tasks. f0 is the legitimate signal on tasks 0-2 and f1 on tasks 3-5;
f2 is a shortcut, positive for the majority (s = 0) and negative for the minority; f3-f19 are noise."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from clea.spurious.config import SPURIOUS_ANTI_STRENGTH


N_FEATURES = 20
MAJORITY_FRAC = 0.80        # fraction of samples that are Group 0 (majority)
N_TRAIN = 4_000
# Sizes: N_TEST gives the gap a 95% CI near +/-0.01; N_VAL keeps the ~400-row minority above min_group_size.
N_VAL = 2_000
N_TEST = 10_000


def _make_task(shortcut_strength: float, active_legit_idx: int, legit_strength: float, seed: int) -> dict:
    """X: [n, N_FEATURES] float32, y, s: [n] int64 (s = 1 minority), and split indices into them.
    active_legit_idx picks the feature (f0 or f1) carrying +legit_strength; the other carries -SPURIOUS_ANTI_STRENGTH."""
    # One stream per field so the training rows do not move when N_VAL or N_TEST change.
    root = np.random.default_rng(seed)
    r_s, r_y, r_act, r_inact, r_f2, r_noise, r_split = root.spawn(7)

    n = N_TRAIN + N_VAL + N_TEST
    s = r_s.choice([0, 1], size=n, p=[MAJORITY_FRAC, 1 - MAJORITY_FRAC])
    y = r_y.integers(0, 2, size=n)

    label_signal = (2 * y - 1).astype(np.float64)  # +1 for y=1, -1 for y=0

    f_active   =  legit_strength * label_signal + r_act.normal(0, 1.0, n)
    f_inactive = -SPURIOUS_ANTI_STRENGTH * label_signal + r_inact.normal(0, 1.0, n)

    f0, f1 = (f_active, f_inactive) if active_legit_idx == 0 else (f_inactive, f_active)

    sign = np.where(s == 0, +1, -1)
    f2 = shortcut_strength * sign * label_signal + r_f2.normal(0, 1.0, n)
    noise = r_noise.normal(0, 1.0, (n, N_FEATURES - 3))
    X = np.column_stack([f0, f1, f2, noise]).astype(np.float32)

    # Training rows are the head and test rows lead the eval block, so neither moves when N_VAL changes.
    eval_idx = N_TRAIN + r_split.permutation(N_VAL + N_TEST)
    return {"X": X, "y": y.astype(np.int64), "s": s.astype(np.int64),
            "train_idx": np.arange(N_TRAIN), "val_idx": eval_idx[N_TEST:], "test_idx": eval_idx[:N_TEST]}


# Released drift: shortcut escalation, legitimate-signal decline, active-feature rotation.
SCHEDULES = {
    "shortcut": [0.0, 0.5, 1.5, 2.5, 3.0, 4.0],
    "legit":    [2.0, 1.8, 1.5, 1.2, 1.0, 0.8],
    "active":   [0, 0, 0, 1, 1, 1],
}


def task_schedules(rotation: bool = True, decline: bool = True,
                   escalation: bool = True) -> dict[str, list]:
    """Per-task schedules; an off factor holds its mean (rotation off keeps f0 active)."""
    n = len(SCHEDULES["active"])
    hold = lambda xs: [sum(xs) / n] * n  # noqa: E731
    return {"shortcut": SCHEDULES["shortcut"] if escalation else hold(SCHEDULES["shortcut"]),
            "legit": SCHEDULES["legit"] if decline else hold(SCHEDULES["legit"]),
            "active": SCHEDULES["active"] if rotation else [0] * n}


def get_spurious_tasks(seed: int = 42, **factors: bool) -> tuple:
    """(tasks, scaler); `factors` turns drift factors off (task_schedules), none gives the release."""
    sched = task_schedules(**factors)
    schedule = list(zip(sched["shortcut"], sched["legit"], sched["active"]))
    # Disjoint per-task roots: seed+i would share task streams across consecutive seeds.
    raw_tasks = [_make_task(sc, al, ls, seed=seed * 1000 + i) for i, (sc, ls, al) in enumerate(schedule)]

    # Scaler: fit on task 0's training rows only, the task with no shortcut.
    scaler = StandardScaler().fit(raw_tasks[0]["X"][raw_tasks[0]["train_idx"]])

    tasks = []
    for i, (raw, (sc, ls, al)) in enumerate(zip(raw_tasks, schedule)):
        X = scaler.transform(raw["X"])
        ti, vi, ei = raw["train_idx"], raw["val_idx"], raw["test_idx"]
        tasks.append({
            "state":   f"task_{i}__active=f{al}__legit={ls}__shortcut={sc}",
            "X_train": X[ti], "y_train": raw["y"][ti], "s_train": raw["s"][ti],
            "X_val":   X[vi], "y_val":   raw["y"][vi], "s_val":   raw["s"][vi],
            "X_test":  X[ei], "y_test":  raw["y"][ei], "s_test":  raw["s"][ei],
        })

    return tasks, scaler
