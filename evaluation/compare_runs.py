#!/usr/bin/env python3
"""Are two runs of the same seed bitwise identical?

Usage: python evaluation/compare_runs.py before/runs/seed0 after/runs/seed0   (or two results files)
A .csv must match byte for byte; arrays must match in keys, shape, dtype and value (NaN only matches NaN).
The top-level `runtime` key, logs, receipts and checkpoints are skipped. Exit status 0 iff everything matches.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

IGNORED_KEYS = {"runtime"}  # wall-clock timings, never reproducible
COMPARED = (".npz", ".npy", ".csv")


def load(path: Path) -> dict:
    """{name: value} for a .npz, or {"": value} for a .npy, with 0-d object arrays unwrapped."""
    if path.suffix == ".npy":
        return {"": unwrap(np.load(path, allow_pickle=True))}
    with np.load(path, allow_pickle=True) as z:
        return {k: unwrap(z[k]) for k in z.files}


def unwrap(v):
    return v.item() if isinstance(v, np.ndarray) and v.dtype == object and v.shape == () else v


def compare(a, b, where: str) -> list[str]:
    """Every difference between a and b, one line each."""
    if isinstance(a, dict) or isinstance(b, dict):
        return compare_dicts(a, b, where)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in compare(x, y, f"{where}[{i}]")]
    return compare_arrays(np.asarray(a), np.asarray(b), where)


def compare_dicts(a, b, where: str) -> list[str]:
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return [f"{where}: dict on one side only"]
    diffs = [f"{where}/{k}: only in {'first' if k in a else 'second'}"
             for k in sorted(set(a) ^ set(b), key=str)]
    return diffs + [d for k in sorted(set(a) & set(b), key=str) for d in compare(a[k], b[k], f"{where}/{k}")]


def compare_arrays(a: np.ndarray, b: np.ndarray, where: str) -> list[str]:
    if a.shape != b.shape or a.dtype != b.dtype:
        return [f"{where}: {a.dtype}{list(a.shape)} vs {b.dtype}{list(b.shape)}"]
    if a.dtype == object:
        return [d for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())) for d in compare(x, y, f"{where}[{i}]")]
    equal_nan = np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating)
    if np.array_equal(a, b, equal_nan=equal_nan):
        return []
    if not np.issubdtype(a.dtype, np.number):
        return [f"{where}: values differ"]
    nan_mismatch = int(np.sum(np.isnan(a) != np.isnan(b))) if equal_nan else 0
    finite = ~(np.isnan(a) | np.isnan(b)) if equal_nan else np.ones(a.shape, bool)
    worst = float(np.max(np.abs(a[finite].astype(float) - b[finite].astype(float)), initial=0.0))
    return [f"{where}: max abs diff {worst:.3e}, {nan_mismatch} NaN-vs-value cell(s)"]


def files_to_compare(a: Path, b: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Pairs of files to compare, and the names present on only one side."""
    if a.is_file() and b.is_file():
        return [(a, b)], []
    if not (a.is_dir() and b.is_dir()):
        raise SystemExit(f"compare two files or two directories, got {a} and {b}")
    names = lambda d: {p.name for p in d.iterdir() if p.suffix in COMPARED}
    na, nb = names(a), names(b)
    return [(a / n, b / n) for n in sorted(na & nb)], [f"{n}: only in {a if n in na else b}" for n in sorted(na ^ nb)]


def compare_files(fa: Path, fb: Path) -> list[str]:
    """Every difference between two results files: byte-exact for .csv, walked otherwise."""
    if fa.suffix == ".csv":
        return [] if fa.read_bytes() == fb.read_bytes() else [f"{fa.name}: contents differ"]
    da, db = load(fa), load(fb)
    for k in IGNORED_KEYS:
        da.pop(k, None), db.pop(k, None)
    return compare(da, db, fa.name)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    pairs, diffs = files_to_compare(Path(sys.argv[1]), Path(sys.argv[2]))
    for fa, fb in pairs:
        diffs += compare_files(fa, fb)
    print(f"compared {len(pairs)} file(s), ignoring {sorted(IGNORED_KEYS)}")
    if diffs:
        print("\nDIFFERENCES:")
        print("\n".join("  " + d for d in diffs[:60]))
        print(f"\nFAIL — {len(diffs)} difference(s).")
        return 1
    print("PASS — bitwise identical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
