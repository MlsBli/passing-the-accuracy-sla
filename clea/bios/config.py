"""Bias in Bios hyperparameters; every neural method shares one architecture and optimizer."""

# The 25 most frequent professions; the 3 rarest would form an unlearnable sixth task.
N_CLASSES = 25

# Pilot knob: rank worst/best group by a per-group loss EMA instead of one batch (0.0 = off, published).
SAFETY_EMA = 0.0

# Architecture
MLP_HIDDEN_DIM    = 256
MLP_DROPOUT       = 0.1
MLP_LR            = 3e-4
MLP_WEIGHT_DECAY  = 1e-4
MLP_EPOCHS        = 30
MLP_BATCH_SIZE    = 512
MLP_GRAD_CLIP     = 3.0
MLP_PATIENCE      = 5
MLP_MIN_DELTA     = 1e-3

# Memory (A-GEM, DER++, FAIR-GEM, Fair-DER++; BIOS FaIRL-insp. uses none)
MEMORY_SIZE_PER_TASK = 800
MEMORY_STRATIFIED    = True
AGEM_MEM_BATCH_SIZE  = 448

# GroupDRO
DRO_ETA = 0.021170810121534184
DRO_ADJ = 2.0997267082736646

# DER++
DERPP_ALPHA = 0.30710573677773717
DERPP_BETA  = 1.7254716573280358

# FAIR-GEM
FAIRGEM_TOP_K = 64
# eps_t = min(alpha, beta * L_DRO); g_safety is unit-norm, so eps is scale-invariant.
FAIRGEM_ALPHA = 0.24437525838895208
FAIRGEM_BETA  = 1.8105311308911887

# Fair-DER++
FAIRDERPP_ALPHA     = 0.2801444283492551
FAIRDERPP_BETA      = 1.9242870058652546
FAIRDERPP_EPS_ALPHA = 0.37920959915707925
FAIRDERPP_EPS_BETA  = 1.0568737096007825

# FSW (Park et al. 2026) — EO variant; ranges follow the reference Bios_EO.sh grid
FSW_ALPHA          = 0.000524833536559974   # gradient-adjustment scale in the linearized group loss
FSW_LAMBDA         = 0.15314724285373518     # current-class accuracy regularizer
FSW_LAMBDA_OLD     = 0.0     # past-class regularizer (0 in the reference Bios scripts)
FSW_TAU            = 4.379673760750782     # replay gradient weight: g <- g_curr + tau * g_mem
FSW_DROP_THRESHOLD = 0.05    # samples below this weight are dropped for the epoch

# FaIRL
FAIRL_LAMBDA        = 0.1661406088171958
FAIRL_EPS           = 1.989138708576197
FAIRL_ADV_DIM       = 64
FAIRL_D_STEP        = 5

SEED = 42

import os
import torch as _torch
from clea import paths
DEVICE = "cuda" if _torch.cuda.is_available() else "cpu"

# Bias-in-Bios dataset
BIOS_DATA_PATH        = os.environ.get("BIOS_DATA_PATH", str(paths.BIOS_DATA))
BIOS_STEP_SIZE        = 5       # professions per CL task → 5 tasks total
BIOS_BERT_BATCH       = 64
BIOS_BERT_MAXLEN      = int(os.environ.get("CLFAIR_BERT_MAXLEN", "32"))  # 32 is the released budget
BIOS_BERT_LR          = 3.4088e-05  # fallback for non-study code paths

# Per-method BERT LRs, so tuning one method leaves the others alone.
JOINT_BERT_LR         = 3.674059202635225e-05
FINETUNE_BERT_LR      = 7.160849144555761e-06
AGEM_BERT_LR          = 4.5477503819816614e-05
GROUPDRO_BERT_LR      = 5.0553451864456875e-06
DERPP_BERT_LR         = 2.6975154833351135e-05
FAIRL_BERT_LR         = 1.6557979750342468e-05
FAIRGEM_BERT_LR       = 2.045610287221892e-05
FAIRDERPP_BERT_LR     = 5.081572060107125e-06
FSW_BERT_LR           = 3.7895176228853744e-05
BIOS_BERT_TRAIN_BATCH = 256
BIOS_BERT_EPOCHS      = 2
BIOS_BERT_FINETUNE    = True   # True → fine-tune BERT end-to-end; False → use cached embeddings


# ---- Control-study knobs. Unset, each one reproduces the released runs. -----
# "fixed" seeds FSW's loader and padding RNG from SEED (the released runs); "run" from --seed.
FSW_BATCH_SEED = os.environ.get("CLFAIR_FSW_BATCH_SEED", "fixed")
if FSW_BATCH_SEED not in ("fixed", "run"):
    raise SystemExit(f"CLFAIR_FSW_BATCH_SEED={FSW_BATCH_SEED!r}; expected fixed or run")


from clea.tuned import apply_tuned as _apply_tuned
_apply_tuned(globals(), os.environ.get("CLFAIR_TUNED"))
