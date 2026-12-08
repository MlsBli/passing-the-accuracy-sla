#!/usr/bin/env python3
"""get_bios_tasks keeps the 32-token cache names, gives other budgets their own token files, reuses label
caches and refuses a wrong-width cache; tuning tunes what check_config_manifest checks, and
defaults to the released disparity mode."""
import contextlib
import inspect
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "bios"))  # tune
sys.path.insert(0, str(ROOT / "evaluation"))  # check_config_manifest
sys.path.insert(0, str(ROOT))
import tune  # noqa: E402
from check_config_manifest import MAPPINGS  # noqa: E402
from clea.bios import data as bios_tasks  # noqa: E402
from clea.bios.fairderpp import FairDERpp  # noqa: E402
from clea.bios.fairgem import FAIRGEM  # noqa: E402


def fake_raw(_data_path):
    """Texts, raw profession ids 100+k with strictly decreasing counts, and gender."""
    rng, texts = np.random.default_rng(0), lambda y: [f"bio {i} {v}" for i, v in enumerate(y)]
    tr_y, te_y = np.repeat(100 + np.arange(25), [60 - c for c in range(25)]), np.repeat(100 + np.arange(25), 12)
    return texts(tr_y), tr_y, rng.integers(0, 2, len(tr_y)), texts(te_y), te_y, rng.integers(0, 2, len(te_y))


def fake_tokenize(texts, cache_path, max_length=32):
    """The real cache contract (load and width-check, or build and save) with a stand-in tokenizer."""
    if not os.path.exists(cache_path):
        np.save(cache_path, np.array([[1 + (sum(map(ord, t)) + j) % 199 for j in range(max_length)] for t in texts]))
    return bios_tasks._checked_ids(cache_path, max_length)


def cache_failures(data: Path) -> list[str]:
    bios_tasks._load_raw_data, bios_tasks._tokenize = fake_raw, fake_tokenize
    build = lambda n: bios_tasks.get_bios_tasks(str(data), bert_max_length=n, compute_frozen_embeds=False)[0]
    t32, names32 = build(32), sorted(p.name for p in data.iterdir())
    labels = {p.name: p.read_bytes() for p in data.glob("*_labels.npy")}
    t128 = build(128)
    failures = [msg for ok, msg in (
        ("train_token_ids.npy" in names32 and not any("_len" in n for n in names32), f"32-token names: {names32}"),
        ((data / "train_token_ids_len128.npy").is_file(), "the 128-token build has no cache of its own"),
        ({p.name: p.read_bytes() for p in data.glob("*_labels.npy")} == labels, "the 128-token build rewrote labels"),
        (all(np.array_equal(a["y_train"], b["y_train"]) for a, b in zip(t32, t128)), "labels differ by budget"),
        (t128[0]["token_ids_train"].shape[1] == 128 and build(32)[0]["token_ids_train"].shape[1] == 32, "token width"),
    ) if not ok]
    np.save(data / "test_token_ids.npy", np.zeros((3, 128), dtype=np.int64))
    with contextlib.suppress(SystemExit):  # the refusal is the expected outcome
        build(32)
        failures.append("a 128-wide cache under the 32-token name was accepted")
    return failures


def tuning_failures() -> list[str]:
    studies = {name: keys for name, _fn, keys in tune.STUDIES}
    return [msg for ok, msg in (
        (all(studies.get(name) == keys for name, keys in MAPPINGS["bios"].items()),
         "check_config_manifest.MAPPINGS disagrees with tune.py's studies"),
        (all(inspect.signature(c).parameters["disparity_mode"].default == "unconditional" for c in (FAIRGEM, FairDERpp)),
         "the released disparity mode is not the default"),
    ) if not ok]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        failures = cache_failures(Path(tmp)) + tuning_failures()
    print("\n".join(failures) or "PASS: token caches per budget, tuning wiring")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
