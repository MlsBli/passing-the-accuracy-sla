"""Per-seed run context: seed parsing, RNG setup and output paths.
No --seed writes to results/<suite>/; --seed N writes to results/<suite>/runs/seedN/."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch


def parse_seed(argv) -> int | None:
    """`--seed N` from argv, or None (single-run mode)."""
    for i, arg in enumerate(argv):
        if arg == "--seed" and i + 1 >= len(argv):
            raise SystemExit("--seed requires an integer argument")
        if arg == "--seed":
            return _seed_int(argv[i + 1], argv[i + 1])
        if arg.startswith("--seed="):
            return _seed_int(arg.split("=", 1)[1], arg)
    return None


def _seed_int(text: str, shown: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise SystemExit(f"--seed expects an integer, got {shown!r}")


class RunContext:
    """config.SEED (read at each call) is the unseeded default; unseeded runs write to `single`."""

    def __init__(self, config, single, runs):
        self.config, self.single, self.runs = config, single, runs

    def output_dir(self, seed: int | None) -> str:
        if seed is None:
            return str(self.single)
        path = os.path.join(self.runs, f"seed{seed}")
        os.makedirs(path, exist_ok=True)
        return path

    def out_path(self, name: str, seed: int | None) -> str:
        return os.path.join(self.output_dir(seed), name)

    def apply_seed(self, seed: int | None) -> int:
        """Seed the global RNGs; returns the seed used."""
        effective = self.config.SEED if seed is None else seed
        torch.manual_seed(effective)  # seeds every CUDA device too
        np.random.seed(effective)
        return effective

    def effective_seed(self, argv=None) -> int:
        """The seed from argv; RNG owners use this, since config.SEED would pin every seed to one buffer."""
        seed = parse_seed(sys.argv if argv is None else argv)
        return self.config.SEED if seed is None else seed

    def describe(self, seed: int | None) -> str:
        if seed is None:
            return f"seed={self.config.SEED} (default, writing to ./)"
        return f"seed={seed} (writing to {self.output_dir(seed)}/)"
