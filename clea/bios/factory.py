"""Bias in Bios task loading for every bios entry point."""

from clea.bios import config as cfg
from clea.bios.data import get_bios_tasks


def get_tasks(need_frozen_embeds=None, seed=None):
    """(tasks, None). need_frozen_embeds defaults to not BIOS_BERT_FINETUNE; seed overrides config.SEED,
    so a --seed sweep varies the train/val split."""
    return get_bios_tasks(
        data_path=cfg.BIOS_DATA_PATH,
        step_size=cfg.BIOS_STEP_SIZE,
        seed=cfg.SEED if seed is None else seed,
        bert_batch_size=cfg.BIOS_BERT_BATCH,
        bert_max_length=cfg.BIOS_BERT_MAXLEN,
        compute_frozen_embeds=not cfg.BIOS_BERT_FINETUNE if need_frozen_embeds is None else need_frozen_embeds,
    )


def is_bert_task(task):
    return "token_ids_train" in task and cfg.BIOS_BERT_FINETUNE
