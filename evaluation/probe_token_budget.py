"""Linear profession and gender probes on frozen bert-base-uncased per token budget; one split, no seeds: observational.

    python evaluation/probe_token_budget.py
"""

from __future__ import annotations

import collections
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import csv_text, rel, write
from clea.paths import BIOS_DIAG

OUT = BIOS_DIAG / "token_budget_probe.csv"

DATASET = "LabHC/bias_in_bios"
ENCODER = "bert-base-uncased"
N_CLASSES = 25          # matches config.N_CLASSES / the task construction
N_TRAIN, N_TEST = 9000, 3000
BUDGETS = (32, 64, 128)


def _take(split: str, n: int) -> list[tuple[str, int, int]]:
    """The first n (text, profession, gender) rows of a streamed split."""
    from datasets import load_dataset

    return [(r.get("hard_text") or r.get("text") or "", int(r["profession"]), int(r["gender"]))
            for r in itertools.islice(load_dataset(DATASET, split=split, streaming=True), n)]


def _embed(tok, bert, texts: list[str], length: int):
    """[n, 768] frozen pooled BERT embeddings of texts, truncated to length tokens."""
    import numpy as np
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            batch = tok(texts[i:i + 64], max_length=length,
                        padding="max_length", truncation=True,
                        add_special_tokens=True, return_tensors="pt")
            out.append(bert(**batch).pooler_output.numpy())
    return np.vstack(out)


def run() -> list[dict]:
    """One row per token budget: profession and gender probe accuracy on frozen BERT."""
    import numpy as np
    from transformers import BertTokenizerFast, BertModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    # Oversample: keeping the top-N professions by training count, as the tasks do, drops rows.
    tr = _take("train", N_TRAIN * 3)
    te = _take("test", N_TEST * 3)
    top = {p for p, _ in collections.Counter(p for _, p, _ in tr).most_common(N_CLASSES)}
    tr = [x for x in tr if x[1] in top][:N_TRAIN]
    te = [x for x in te if x[1] in top][:N_TEST]
    lab = {p: i for i, p in enumerate(sorted(top))}

    ytr, yte = (np.array([lab[p] for _, p, _ in xs]) for xs in (tr, te))
    gtr, gte = (np.array([g for _, _, g in xs]) for xs in (tr, te))

    tok = BertTokenizerFast.from_pretrained(ENCODER)
    bert = BertModel.from_pretrained(ENCODER).eval()

    rows = []
    for length in BUDGETS:
        etr = _embed(tok, bert, [t for t, _, _ in tr], length)
        ete = _embed(tok, bert, [t for t, _, _ in te], length)
        prof = LogisticRegression(max_iter=3000).fit(etr, ytr)
        gend = LogisticRegression(max_iter=3000).fit(etr, gtr)
        rows.append({
            "encoder": ENCODER,
            "probe": "linear_on_frozen_pooled",
            "n_train": len(tr),
            "n_test": len(te),
            "n_classes": len(top),
            "max_length": length,
            "configured": int(length == 32),
            "profession_balacc": f"{balanced_accuracy_score(yte, prof.predict(ete)):.4f}",
            "gender_auc": f"{roc_auc_score(gte, gend.predict_proba(ete)[:, 1]):.4f}",
        })
        print(f"  max_length={length:3d}  profession BalAcc "
              f"{rows[-1]['profession_balacc']}  gender AUC {rows[-1]['gender_auc']}",
              flush=True)
    return rows


def main() -> int:
    rows = run()
    write({OUT: csv_text(rows, lineterminator="\r\n")}, overwrite=True)  # csv's default line ending, as before
    print(f"Wrote {rel(OUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
