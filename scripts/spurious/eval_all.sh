#!/usr/bin/env bash
# eval_all.sh - Spurious Shift pipeline: train, reeval, ablations and tradeoff per seed into
# results/spurious/runs/seed<N>/, then aggregate, audit and figures. It retrains with --fresh.
#   bash scripts/spurious/eval_all.sh                 # seeds 0-4 (default; the paper uses 0-9)
#   SEEDS="0 1 2" bash scripts/spurious/eval_all.sh   # choose the seeds
# Env: PYTHON_BIN (default python); SKIP_ABLATIONS=1, SKIP_TRADEOFF=1 and SKIP_DECOMPOSITION=1
#   skip those stages (and make the audit non-strict).
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
read -r -a PY <<< "${PYTHON_BIN}"
read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$ROOT/scripts/spurious"; ANALYSIS="$ROOT/evaluation/spurious"
skip() { [ "${!1:-0}" = "1" ]; }

for s in "${SEEDS[@]}"; do
  echo "==> seed ${s}: train, reeval, ablations, tradeoff"
  "${PY[@]}" "$HERE"/train.py --fresh --seed "$s"
  "${PY[@]}" "$HERE"/train.py --reeval --seed "$s"
  skip SKIP_ABLATIONS || "${PY[@]}" "$HERE"/run_ablations.py --fresh --seed "$s"
  skip SKIP_TRADEOFF || "${PY[@]}" "$HERE"/sweep_tradeoff.py --seed "$s"
done

echo "==> [aggregate] across seeds"
"${PY[@]}" "$ANALYSIS"/aggregate.py --seeds "${SEEDS[@]}"
"${PY[@]}" "$ANALYSIS"/aggregate.py --sync-test-view
skip SKIP_ABLATIONS || "${PY[@]}" "$ANALYSIS"/aggregate.py --ablations --seeds "${SEEDS[@]}"
skip SKIP_TRADEOFF || "${PY[@]}" "$ANALYSIS"/aggregate.py --tradeoff --seeds "${SEEDS[@]}"
skip SKIP_DECOMPOSITION || "${PY[@]}" "$ROOT"/evaluation/decompose.py --code-dir "$ROOT/clea/spurious" \
  --python "${PYTHON_BIN}" --seeds "${SEEDS[@]}"

echo "==> [audit]"
STRICT="--strict"
for stage in SKIP_ABLATIONS SKIP_TRADEOFF SKIP_DECOMPOSITION; do
  if skip "$stage"; then STRICT=""; fi
done
"${PY[@]}" "$ROOT"/evaluation/audit_results.py --benchmark spurious ${STRICT} --expected-seeds "${SEEDS[@]}"

echo "==> [figures]"
"${PY[@]}" "$ANALYSIS"/plot_motivation.py
"${PY[@]}" "$ANALYSIS"/plot_results.py
skip SKIP_ABLATIONS || "${PY[@]}" "$ANALYSIS"/plot_ablations.py
echo "Figures in: $ROOT/results/figures/spurious/"
