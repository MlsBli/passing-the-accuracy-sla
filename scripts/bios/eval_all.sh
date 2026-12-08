#!/usr/bin/env bash
# eval_all.sh — Bias in Bios pipeline: per-seed evals, aggregate, audit and figures.
#   Single run: after train.py wrote results/bios/checkpoint.pt,  PYTHON_BIN="uv run python" bash scripts/bios/eval_all.sh
#   Seed sweep: SEEDS="0 1 2" bash scripts/bios/eval_all.sh  trains + evaluates each seed into runs/seed<N>/
#     (a full BERT pass per seed, so choose the seeds deliberately).
# Env: PYTHON_BIN (default python); SEEDS (empty = single run); SKIP_TRAIN=1 reuses runs/seed<N>/checkpoint.pt;
#   FORCE_EVALS=1 recomputes cached eval stages; FORCE_FRESH=1 discards per-seed progress and retrains every seed;
#   SKIP_AGGREGATE=1 does per-seed work only — required when seed groups run concurrently, since aggregate,
#   audit and figures write shared files. Run those once afterwards.
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SEEDS="${SEEDS:-}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
FORCE_FRESH="${FORCE_FRESH:-0}"
SKIP_AGGREGATE="${SKIP_AGGREGATE:-0}"
read -r -a PYTHON_CMD <<< "${PYTHON_BIN}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$ROOT/scripts/bios"; ANALYSIS="$ROOT/evaluation/bios"
RES="$ROOT/results/bios"  # clea/paths.py: BIOS, with runs/ for seeded runs
read -r -a RUN_SEEDS <<< "${SEEDS}"

echo "==> [preflight] CUDA, replay budget, config vs tuning manifest"
"${PYTHON_CMD[@]}" "$ROOT"/evaluation/gpu_preflight.py

evals_for() {
  # $1 is either empty (single run) or "--seed N"
  local seed_arg="$1"
  local label="${seed_arg:-single run}"
  local out="$RES"
  if [ -n "${seed_arg}" ]; then out="$RES/runs/seed${seed_arg##* }"; fi

  # A stage whose artifact exists is skipped, so an interrupted seed resumes by stage.
  stage() {
    local name="$1" marker="$2"; shift 2
    if [ "${FORCE_EVALS:-0}" != "1" ] && [ -f "${out}/${marker}" ]; then
      echo "==> [${name}] ${label} — cached, skipping"
      return 0
    fi
    echo "==> [${name}] ${label}"
    local script="$1"; shift
    "${PYTHON_CMD[@]}" "$HERE/$script" "$@" ${seed_arg}
  }

  stage "reeval"       results_test.npz              train.py --reeval
  stage "retune"       results_retune_fair.npz       retune_head.py
  stage "probe-shared" results_probe_shared_fair.npz retune_head.py --shared-reference
  stage "knn"          results_knn_shared.npz        eval_readouts.py
  stage "ttbudget"     ttbudget.csv                  eval_ttbudget.py
  stage "leakage"      results_leakage.npy           probe_leakage.py --test
  # Last, because its output marks the seed complete.
  stage "ncm"          results_ncm_full.npz          eval_ncm.py
}

if [ -z "${SEEDS}" ]; then
  if [ ! -f "$RES/checkpoint.pt" ]; then
    echo "ERROR: checkpoint.pt not found. Run train.py first, or set SEEDS to sweep." >&2
    exit 1
  fi
  evals_for ""
else
  echo "Seeds: ${SEEDS}  (each is a full BERT pass over all tasks and methods)"
  for s in "${RUN_SEEDS[@]}"; do
    if [ "${SKIP_TRAIN}" != "1" ]; then
      seed_dir="$RES/runs/seed${s}"
      if [ "${FORCE_FRESH}" = "1" ]; then
        echo "==> [train]    --seed ${s} (forced fresh)"
        "${PYTHON_CMD[@]}" "$HERE"/train.py --fresh --seed "${s}"
      elif [ -f "${seed_dir}/results.npz" ]; then
        echo "==> [train]    --seed ${s} already complete; reusing results"
      elif [ -f "${seed_dir}/checkpoint.pt" ]; then
        echo "==> [train]    --seed ${s} resuming checkpoint"
        "${PYTHON_CMD[@]}" "$HERE"/train.py --seed "${s}"
      else
        echo "==> [train]    --seed ${s} (fresh)"
        "${PYTHON_CMD[@]}" "$HERE"/train.py --fresh --seed "${s}"
      fi
    fi
    evals_for "--seed ${s}"
  done

  if [ "${SKIP_AGGREGATE}" = "1" ]; then
    echo "==> [aggregate] skipped (SKIP_AGGREGATE=1) -- run it once after all groups finish"
    exit 0
  fi

  echo "==> [aggregate] across seeds"
  "${PYTHON_CMD[@]}" "$ANALYSIS"/aggregate.py --all --seeds "${RUN_SEEDS[@]}"
  "${PYTHON_CMD[@]}" "$HERE"/eval_ttbudget.py --aggregate --seeds "${RUN_SEEDS[@]}"
fi

echo "==> [audit] Result provenance and claim checks"
AUDIT_ARGS=(--benchmark bios)
if [ -n "${SEEDS}" ]; then
  AUDIT_ARGS+=(--expected-seeds "${RUN_SEEDS[@]}")
  if [ "${#RUN_SEEDS[@]}" -ge 3 ]; then AUDIT_ARGS+=(--strict); fi
fi
"${PYTHON_CMD[@]}" "$ROOT"/evaluation/audit_results.py "${AUDIT_ARGS[@]}"

echo "==> [figures]"
"${PYTHON_CMD[@]}" "$ANALYSIS"/plot_results.py --test                # deployed head — primary (also the default)
"${PYTHON_CMD[@]}" "$ANALYSIS"/plot_results.py --retune              # encoder probe — diagnostic
"${PYTHON_CMD[@]}" "$ANALYSIS"/plot_results.py --retune-fair         # fair encoder probe — diagnostic
"${PYTHON_CMD[@]}" "$ANALYSIS"/plot_ncm.py
echo "Done. Figures in $ROOT/results/figures/bios/"
