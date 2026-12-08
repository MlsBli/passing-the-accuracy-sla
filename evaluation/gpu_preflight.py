#!/usr/bin/env python3
"""Fail before a Bias in Bios GPU sweep starts: CUDA visible, the 800/448 replay budget, and config.py
(after any CLFAIR_TUNED override) matching the tuning manifest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
import torch  # noqa: E402

from check_config_manifest import MAPPINGS, check  # noqa: E402
from clea.bios import config  # noqa: E402


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("GPU PREFLIGHT FAILED: PyTorch cannot see CUDA")
    if config.MEMORY_SIZE_PER_TASK != 800 or config.AGEM_MEM_BATCH_SIZE != 448:
        raise SystemExit("GPU PREFLIGHT FAILED: replay budget must be 800 samples/task with batch size 448")
    runtime = {k: getattr(config, k) for mapping in MAPPINGS["bios"].values() for k in mapping}
    if failures := check("bios", runtime)[0]:
        raise SystemExit("GPU PREFLIGHT FAILED: config disagrees with the tuning manifest:\n  " + "\n  ".join(failures))
    print(f"GPU preflight passed: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
