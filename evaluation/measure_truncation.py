"""How much of a Bias in Bios biography the 32-token budget discards (not how a model would change).

    python evaluation/measure_truncation.py [--check]
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.outputs import check, check_flag, csv_text, rel, write
from clea.paths import BIOS_DIAG

OUT = BIOS_DIAG / "truncation_summary.csv"

DATASET = "LabHC/bias_in_bios"
TOKENIZER = "bert-base-uncased"
N_SAMPLE = 20000
BUDGETS = (32, 64, 128)
CONFIGURED = 32   # config.BIOS_BERT_MAXLEN


def measure() -> list[dict]:
    import numpy as np
    from datasets import load_dataset
    from transformers import BertTokenizerFast

    ds = load_dataset(DATASET, split="train", streaming=True)
    texts = [row.get("hard_text") or row.get("text") or "" for row in itertools.islice(ds, N_SAMPLE)]
    tok = BertTokenizerFast.from_pretrained(TOKENIZER)
    # [CLS]/[SEP] count against the budget, as in _tokenize: 32 leaves 30 content wordpieces.
    lens = np.array([len(tok.encode(t, add_special_tokens=True, truncation=False))
                     for t in texts])

    return [{"dataset": DATASET, "split": "train", "n_sampled": str(len(lens)), "max_length": str(b),
             "configured": str(int(b == CONFIGURED)), "mean_tokens_untruncated": f"{lens.mean():.1f}",
             "median_tokens_untruncated": f"{np.median(lens):.0f}",
             "p90_tokens_untruncated": f"{np.percentile(lens, 90):.0f}",
             "max_tokens_untruncated": str(int(lens.max())),
             "pct_bios_truncated": f"{100 * (lens > b).mean():.1f}",
             "pct_wordpieces_kept": f"{100 * np.minimum(lens, b).sum() / lens.sum():.1f}"} for b in BUDGETS]


def main() -> int:
    is_check = check_flag(__doc__.split("\n\n")[0])
    rows = measure()  # needs network and HF datasets; streaming order is fixed, so reruns reproduce
    text = csv_text(rows, lineterminator="\r\n")  # tracked as CRLF
    if is_check:
        return check({OUT: text}, "python evaluation/measure_truncation.py")
    write({OUT: text}, overwrite=True)
    cfg = next(r for r in rows if r["configured"] == "1")
    print(f"Wrote {rel(OUT)}")
    print(f"  {cfg['n_sampled']} bios sampled; mean {cfg['mean_tokens_untruncated']} "
          f"wordpieces untruncated")
    print(f"  at max_length={cfg['max_length']}: {cfg['pct_bios_truncated']}% of bios "
          f"truncated, {cfg['pct_wordpieces_kept']}% of wordpieces kept")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
