#!/usr/bin/env bash
# campaign.sh — the whole Bias in Bios GPU plan: a gate seed, the other seeds, aggregates, the strict audit
# and the frozen arm. Gate: stop if seed 0 lacks any study's artifact, so a script error costs one seed.
#   tmux new -s campaign; BIOS_DATA_PATH=/workspace/bios-data bash scripts/campaign.sh
# Env: SEEDS (default 0-9), SKIP_FROZEN=1, STEP_DIAG_SEEDS, and LOG, BIOS_DATA_PATH and
#   FROZEN_CLONE, which default to /workspace paths.
set -euo pipefail

SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
LOG="${LOG:-/workspace/campaign.log}"
PY="uv run python"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERE="$ROOT/scripts/bios"; ANALYSIS="$ROOT/evaluation/bios"
RES="results/bios"  # clea/paths.py: BIOS, relative to a tree root
export BIOS_DATA_PATH="${BIOS_DATA_PATH:-/workspace/bios-data}"
mkdir -p "$BIOS_DATA_PATH"

exec > >(tee -a "$LOG") 2>&1
echo "=== campaign start $(date -u +%FT%TZ)  seeds: $SEEDS ==="

cd "$ROOT"  # uv run finds the repository's .venv from here
FIRST="${SEEDS%% *}"; REST="${SEEDS#* }"; [ "$REST" = "$SEEDS" ] && REST=""

echo "=== [gate] seed $FIRST ==="
SEEDS="$FIRST" PYTHON_BIN="$PY" FORCE_FRESH=1 bash "$HERE/eval_all.sh"

for f in checkpoint.pt results_probe_shared.npz results_knn_shared.npz ttbudget.csv; do
  [ -f "$ROOT/$RES/runs/seed$FIRST/$f" ] || { echo "GATE FAILED: $RES/runs/seed$FIRST/$f missing. Stopping."; exit 1; }
done
echo "=== [gate] passed — all new studies produced artifacts ==="

if [ -n "$REST" ]; then
  echo "=== [campaign] seeds $REST ==="
  SEEDS="$REST" PYTHON_BIN="$PY" FORCE_FRESH=1 bash "$HERE/eval_all.sh"
fi

# Step diagnostic: CLFAIR_STEP_DIAG=1 needs an instrumented retrain of STEP_DIAG_SEEDS; it reproduces the result matrices exactly.
if [ -n "${STEP_DIAG_SEEDS:-}" ]; then
  echo "=== [step-diag] instrumented re-run: seeds $STEP_DIAG_SEEDS ==="
  for s in $STEP_DIAG_SEEDS; do
    CLFAIR_STEP_DIAG=1 $PY "$HERE/train.py" --fresh --seed "$s"
  done
fi

echo "=== [aggregate] all seeds ==="
$PY "$ANALYSIS/aggregate.py" --all --seeds $SEEDS
$PY "$HERE/eval_ttbudget.py" --aggregate --seeds $SEEDS
$PY "$ROOT/evaluation/audit_results.py" --benchmark bios --strict --expected-seeds $SEEDS

if [ "${SKIP_FROZEN:-0}" != "1" ]; then
  echo "=== [frozen arm] separate clone ==="
  FZ="${FROZEN_CLONE:-/workspace/clfair-frozen}"
  [ -d "$FZ" ] || git clone "$ROOT" "$FZ"
  # The clone carries the tracked main-arm runs/; left in, a failed frozen stage would pass them off as frozen.
  rm -rf "$FZ/$RES/runs"
  # The main clone's CUDA wheel: PyPI torch can be a different build, and this arm is compared against the main one.
  cd "$FZ" && uv venv --python 3.11
  uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install -r requirements.txt
  $PY -c "import torch; print('frozen-arm torch', torch.__version__)"
  sed -i 's/^BIOS_BERT_FINETUNE    = True/BIOS_BERT_FINETUNE    = False/' clea/bios/config.py
  grep -q "^BIOS_BERT_FINETUNE    = False" clea/bios/config.py || { echo "frozen flag not set"; exit 1; }
  for s in $SEEDS; do
    $PY scripts/bios/train.py --fresh --seed "$s"
    $PY scripts/bios/train.py --reeval --seed "$s"
    $PY scripts/bios/retune_head.py --seed "$s"
    $PY scripts/bios/eval_ncm.py --seed "$s"
  done
  $PY evaluation/bios/aggregate.py --all --seeds $SEEDS
fi

echo "=== campaign done $(date -u +%FT%TZ) ==="
