"""Bias in Bios (De-Arteaga et al. 2019): 25 professions as 5 class-incremental tasks, gender (0=male, 1=female) sensitive.
Per split: token_ids_* int64 [n, 32], X_* float32 [n, 768] frozen embeddings, y_*/s_* int64 [n]."""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def _load_pkl(path):
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def _unpack_pkl(raw):
    """(texts, labels, genders) from dict records ('hard_text', 'p', 'g') or 4-tuples (_, text, p, g)."""
    texts, ys, gs = [], [], []
    for item in raw:
        if isinstance(item, dict):
            txt = item["hard_text"]
            y   = item["p"]
            g   = item["g"]
        elif hasattr(item, "__len__") and len(item) == 4:
            _, txt, y, g = item
        else:
            raise ValueError(
                f"_unpack_pkl: unexpected record type {type(item)}. "
                "Expected a dict with keys 'hard_text'/'p'/'g' (De-Arteaga et al.) "
                "or a 4-tuple (_, text, profession, gender)."
            )
        texts.append(txt)
        ys.append(int(y))
        gs.append(int(g))
    return texts, np.array(ys, dtype=np.int64), np.array(gs, dtype=np.int64)


_HF_DOWNLOAD_SCRIPT = r"""
import sys, os
import huggingface_hub, pandas as pd

data_path = sys.argv[1]
os.makedirs(data_path, exist_ok=True)

api = huggingface_hub.HfApi()
all_files = list(api.list_repo_files("LabHC/bias_in_bios", repo_type="dataset"))
parquet = [f for f in all_files if f.endswith(".parquet")]

def pick(keyword):
    hits = sorted(f for f in parquet if f"/{keyword}" in f)
    return hits or sorted(f for f in parquet if keyword in f)

train_files, test_files = pick("train"), pick("test")
if not train_files or not test_files:
    print(f"ERROR: could not find train/test parquet in {parquet}", file=sys.stderr)
    sys.exit(1)

def load_split(files):
    dfs = []
    for fname in files:
        local = huggingface_hub.hf_hub_download(
            "LabHC/bias_in_bios", fname, repo_type="dataset"
        )
        dfs.append(pd.read_parquet(local))
    return pd.concat(dfs, ignore_index=True)

train_df = load_split(train_files)
test_df  = load_split(test_files)
train_df.to_parquet(os.path.join(data_path, "_hf_train.parquet"), index=False)
test_df.to_parquet( os.path.join(data_path, "_hf_test.parquet"),  index=False)
print(f"Downloaded: {len(train_df):,} train  {len(test_df):,} test", flush=True)
"""


def _download_parquet(data_path: str):
    import subprocess, sys

    print("  Downloading LabHC/bias_in_bios from HuggingFace Hub (subprocess)...")
    proc = subprocess.Popen([sys.executable, "-c", _HF_DOWNLOAD_SCRIPT, data_path],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(" ", line, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(
            "HuggingFace download subprocess failed.\n"
            "Place train.pkl and test.pkl manually in data_path as a fallback."
        )


def _load_from_huggingface(data_path: str):
    """Download via a subprocess to avoid Colab's PicklingError; cached parquet skips it."""
    train_pq = os.path.join(data_path, "_hf_train.parquet")
    test_pq  = os.path.join(data_path, "_hf_test.parquet")

    if not (os.path.exists(train_pq) and os.path.exists(test_pq)):
        _download_parquet(data_path)

    import pandas as pd
    train_df = pd.read_parquet(train_pq)
    test_df  = pd.read_parquet(test_pq)

    tr_texts = train_df["hard_text"].tolist()
    tr_y     = train_df["profession"].to_numpy(dtype=np.int64)
    tr_g     = train_df["gender"].to_numpy(dtype=np.int64)
    te_texts = test_df["hard_text"].tolist()
    te_y     = test_df["profession"].to_numpy(dtype=np.int64)
    te_g     = test_df["gender"].to_numpy(dtype=np.int64)
    print(f"  Loaded: {len(tr_texts):,} train  {len(te_texts):,} test")
    return tr_texts, tr_y, tr_g, te_texts, te_y, te_g


def _load_raw_data(data_path):
    train_pkl = os.path.join(data_path, "train.pkl")
    test_pkl  = os.path.join(data_path, "test.pkl")

    if os.path.exists(train_pkl) and os.path.exists(test_pkl):
        print("  Loading from pkl files...")
        tr_texts, tr_y, tr_g = _unpack_pkl(_load_pkl(train_pkl))
        te_texts, te_y, te_g = _unpack_pkl(_load_pkl(test_pkl))
        print(f"  Loaded: {len(tr_texts):,} train  {len(te_texts):,} test")
        return tr_texts, tr_y, tr_g, te_texts, te_y, te_g

    print("  pkl files not found — downloading from HuggingFace Hub...")
    return _load_from_huggingface(data_path)


def _frequency_labels(train_y_raw: np.ndarray, test_y_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Labels 0..K-1 by training frequency, most frequent first (as FaIRL); y_raw: [n]."""
    unique_labels, counts = np.unique(train_y_raw, return_counts=True)
    order = unique_labels[np.argsort(counts)[::-1]]
    o2id  = {orig: new for new, orig in enumerate(order)}
    # The test split must not contain profession labels absent from training.
    unknown_labels = set(test_y_raw.tolist()) - set(o2id.keys())
    if unknown_labels:
        raise ValueError(
            f"Test split contains profession label(s) not present in training: "
            f"{unknown_labels}.  This usually means the HuggingFace dataset split "
            "has changed — re-download or filter the test set to known labels."
        )
    train_y = np.array([o2id[y] for y in train_y_raw], dtype=np.int64)
    test_y  = np.array([o2id[y] for y in test_y_raw],  dtype=np.int64)
    return train_y, test_y


def _checked_ids(cache_path: str, max_length: int) -> np.ndarray:
    """Cached token ids [n, max_length]; refuses a cache built at another budget."""
    ids = np.load(cache_path)
    if ids.shape[1] != max_length:
        raise SystemExit(
            f"Token cache {cache_path} has width {ids.shape[1]} but bert_max_length={max_length}. "
            "Delete it to re-tokenize.")
    return ids


def _tokenize(texts, cache_path, max_length=32):
    """Cached int64 token ids [n, max_length], tokenized as FaIRL's bios_loader.py does."""
    if os.path.exists(cache_path):
        print(f"    Loading cached token IDs from {os.path.basename(cache_path)}")
        return _checked_ids(cache_path, max_length)

    from transformers import BertTokenizerFast
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

    print(f"    Tokenizing {len(texts):,} texts (max_len={max_length}) ...")
    ids = np.array(
        [tokenizer.encode(txt, max_length=max_length, padding="max_length",
                          truncation=True, add_special_tokens=True)
         for txt in tqdm(texts)],
        dtype=np.int64,
    )
    np.save(cache_path, ids)
    print(f"    Cached to {cache_path}")
    return ids


def _compute_bert_pooled(token_ids, cache_path, batch_size=64):
    """Cached frozen BERT pooled embeddings [n, 768], for the sklearn baselines only."""
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if len(cached) == len(token_ids):
            print(f"    Loading cached embeddings from {os.path.basename(cache_path)}")
            return cached
        print(f"    Cached embeddings ({len(cached):,} rows) do not match "
              f"{len(token_ids):,} requested rows — recomputing.")

    import torch
    from transformers import BertModel

    print(f"    Computing frozen BERT embeddings for {len(token_ids):,} samples ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BertModel.from_pretrained("bert-base-uncased").to(device)
    model.eval()

    all_embs = []
    ids_t = torch.tensor(token_ids, dtype=torch.long)
    for i in tqdm(range(0, len(ids_t), batch_size)):
        batch = ids_t[i: i + batch_size].to(device)
        with torch.no_grad():
            out = model(batch)
        all_embs.append(out.pooler_output.cpu().numpy())

    embeddings = np.concatenate(all_embs, axis=0).astype(np.float32)
    np.save(cache_path, embeddings)
    print(f"    Cached to {cache_path}")
    return embeddings


def _shared_labels(label_caches, n_train: int, n_test: int):
    """(train_y, test_y, train_g, test_g) from the caches, or None if any is missing; checks row counts."""
    if not all(os.path.exists(p) for p in label_caches):
        return None
    # Reuse labels from another budget: re-sorting by frequency could reorder ties.
    train_y, test_y, train_g, test_g = (np.load(p) for p in label_caches)
    if (len(train_y), len(test_y)) != (n_train, n_test):
        raise SystemExit("cached *_labels.npy do not match the raw data's size; delete "
                         "the label and gender caches to rebuild them")
    return train_y, test_y, train_g, test_g


def _load_tokens_and_labels(data_path, tag, bert_max_length):
    """(train_ids, test_ids, train_y, test_y, train_g, test_g), building missing caches; ids int64 [n, L]."""
    train_ids_cache = os.path.join(data_path, f"train_token_ids{tag}.npy")
    test_ids_cache  = os.path.join(data_path, f"test_token_ids{tag}.npy")
    train_y_cache   = os.path.join(data_path, "train_labels.npy")
    test_y_cache    = os.path.join(data_path, "test_labels.npy")
    train_g_cache   = os.path.join(data_path, "train_gender.npy")
    test_g_cache    = os.path.join(data_path, "test_gender.npy")

    label_caches = (train_y_cache, test_y_cache, train_g_cache, test_g_cache)

    if all(os.path.exists(p) for p in (train_ids_cache, test_ids_cache, *label_caches)):
        print("Loading Bios from cache (no raw data needed)...")
        train_ids = _checked_ids(train_ids_cache, bert_max_length)
        test_ids  = _checked_ids(test_ids_cache, bert_max_length)
        return (train_ids, test_ids, *(np.load(p) for p in label_caches))

    print("Loading Bios raw data...")
    tr_texts, train_y_raw, train_g, te_texts, test_y_raw, test_g = \
        _load_raw_data(data_path)
    cached = _shared_labels(label_caches, len(tr_texts), len(te_texts))
    if cached is None:
        train_y, test_y = _frequency_labels(train_y_raw, test_y_raw)
    else:
        train_y, test_y, train_g, test_g = cached

    print("Tokenizing...")
    train_ids = _tokenize(tr_texts, train_ids_cache, max_length=bert_max_length)
    test_ids  = _tokenize(te_texts, test_ids_cache,  max_length=bert_max_length)

    for path, arr in zip(label_caches, (train_y, test_y, train_g, test_g)):
        np.save(path, arr)
    return train_ids, test_ids, train_y, test_y, train_g, test_g


def _build_task(step, step_size, n_classes, train, test, val_frac, seed):
    """Task `step`: professions [step*step_size, (step+1)*step_size) with a stratified val split."""
    train_ids, train_X, train_y, train_g = train
    test_ids, test_X, test_y, test_g = test
    lo = step * step_size
    hi = min(n_classes, (step + 1) * step_size)
    task_labels = list(range(lo, hi))
    task_name   = f"task_{step}__professions={lo}-{hi-1}"

    tr_mask = np.isin(train_y, task_labels)
    ids_all = train_ids[tr_mask]
    X_all   = train_X[tr_mask]
    y_all   = train_y[tr_mask]
    s_all   = train_g[tr_mask]

    # Stratify on profession × gender so rare cells stay represented.
    tr_idx, val_idx = train_test_split(np.arange(len(y_all)), test_size=val_frac, random_state=seed,
                                       stratify=np.array([f"{y}_{s}" for y, s in zip(y_all, s_all)]))

    te_mask = np.isin(test_y, task_labels)
    ids_te  = test_ids[te_mask]
    X_te    = test_X[te_mask]
    y_te    = test_y[te_mask]
    s_te    = test_g[te_mask]

    male_frac = (s_all[tr_idx] == 0).mean()
    print(f"  Task {step} (professions {lo}-{hi-1}): "
          f"{len(tr_idx):,} train  {len(val_idx):,} val  {len(y_te):,} test | "
          f"M/F {male_frac:.2f}/{1-male_frac:.2f}")

    return {
        "state":            task_name,
        "token_ids_train":  ids_all[tr_idx].astype(np.int64),
        "token_ids_val":    ids_all[val_idx].astype(np.int64),
        "token_ids_test":   ids_te.astype(np.int64),
        "X_train":          X_all[tr_idx].astype(np.float32),
        "X_val":            X_all[val_idx].astype(np.float32),
        "X_test":           X_te.astype(np.float32),
        "y_train":          y_all[tr_idx].astype(np.int64),
        "y_val":            y_all[val_idx].astype(np.int64),
        "y_test":           y_te.astype(np.int64),
        "s_train":          s_all[tr_idx].astype(np.int64),
        "s_val":            s_all[val_idx].astype(np.int64),
        "s_test":           s_te.astype(np.int64),
    }


_BERT_POOLED_DIM = 768   # bert-base pooled width


def _frozen_embeddings(train_ids, test_ids, data_path, tag, compute, batch_size):
    """Frozen embeddings [n, 768] for train and test (sklearn baselines only)."""
    train_emb_cache = os.path.join(data_path, f"train_bert_pooled{tag}.npy")
    test_emb_cache  = os.path.join(data_path, f"test_bert_pooled{tag}.npy")
    # compute=False returns zero placeholders: fine-tuning needs only the shape.
    if compute:
        print("Getting frozen BERT embeddings for sklearn baselines...")
        train_X = _compute_bert_pooled(train_ids, train_emb_cache, batch_size=batch_size)
        test_X  = _compute_bert_pooled(test_ids,  test_emb_cache,  batch_size=batch_size)
    else:
        print("Skipping frozen BERT embeddings (BERT fine-tune mode — unused by neural methods).")
        train_X = np.zeros((len(train_ids), _BERT_POOLED_DIM), dtype=np.float32)
        test_X  = np.zeros((len(test_ids),  _BERT_POOLED_DIM), dtype=np.float32)
    return train_X, test_X


def _top_professions(n_classes, train_ids, test_ids, train_y, test_y, train_g, test_g):
    """The arrays restricted to labels < n_classes, the most frequent professions; the 3 rarest would
    form a sixth task too small to learn (~14 optimizer steps)."""
    if int(train_y.max()) + 1 <= n_classes:
        return train_ids, test_ids, train_y, test_y, train_g, test_g
    keep_tr, keep_te = train_y < n_classes, test_y < n_classes
    kept = (train_ids[keep_tr], test_ids[keep_te], train_y[keep_tr], test_y[keep_te],
            train_g[keep_tr], test_g[keep_te])
    print(f"Filtered to the {n_classes} most frequent professions "
          f"({keep_tr.sum():,} train / {keep_te.sum():,} test rows kept).")
    return kept




def get_bios_tasks(
    data_path: str,
    step_size: int = 5,
    val_frac: float = 0.15,
    seed: int = 42,
    bert_batch_size: int = 64,
    bert_max_length: int = 32,
    compute_frozen_embeds: bool = True,
) -> tuple[list[dict], None]:
    """(tasks, None): one dict per task with the arrays in the module docstring plus `state`."""
    os.makedirs(data_path, exist_ok=True)

    # Token and embedding caches are per budget; label and gender caches are shared.
    tag = "" if bert_max_length == 32 else f"_len{bert_max_length}"
    from clea.bios.config import N_CLASSES
    train_ids, test_ids, train_y, test_y, train_g, test_g = _top_professions(
        N_CLASSES, *_load_tokens_and_labels(data_path, tag, bert_max_length))

    n_classes = int(train_y.max()) + 1
    assert n_classes == N_CLASSES, (
        f"Dataset has {n_classes} professions but config.N_CLASSES={N_CLASSES}. "
        "Update N_CLASSES in config.py to match the dataset."
    )

    train_X, test_X = _frozen_embeddings(train_ids, test_ids, data_path, tag,
                                         compute_frozen_embeds, bert_batch_size)

    n_tasks = (n_classes + step_size - 1) // step_size

    print(f"\nBuilding {n_tasks} tasks ({step_size} professions/task, {n_classes} total):")
    tasks = [_build_task(step, step_size, n_classes, (train_ids, train_X, train_y, train_g),
                         (test_ids, test_X, test_y, test_g), val_frac, seed)
             for step in range(n_tasks)]
    return tasks, None
