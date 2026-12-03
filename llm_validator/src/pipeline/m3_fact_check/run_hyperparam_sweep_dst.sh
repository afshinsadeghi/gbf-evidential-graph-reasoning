#!/bin/bash
# run_hyperparam_sweep_dst.sh
# ---------------------------
# 4D hyperparameter sweep over DST decision-making knobs, run on the
# second-pass-rescored triples. No LLM calls. Pure math + Qwen embedding
# cache lookups.
#
# Knobs swept:
#   tau_sim  in {0.60, 0.65, 0.70, 0.75, 0.80, 0.85}
#   gamma    in {1.0, 1.2, 1.5, 2.0}     — NEI-abstention threshold
#   power    in {2, 4}                    — BBA amplitude norm (L2 vs L4)
#   epsilon  in {0.00, 0.05, 0.10}        — per-triple mass prefilter
# = 144 combinations per mode.
#
# Two variants per combo:
#   (i) Pure DST verdict — no Vanilla-LLM fallback (`--use-hybrid-fallback` unset)
#  (ii) Hybrid — with Vanilla-LLM fallback on NEI (`--use-hybrid-fallback`)
#
# Output tree:
#   results/scores_averitec_baseline_hyperparam_sweep/
#     ├── docs/hyperparam_sweep_docs_<ts>.csv              (pure DST)
#     ├── docs/hyperparam_sweep_docs_hybrid_<ts>.csv       (with fallback)
#     ├── gold/ ...
#     └── answer/ ...
#
# Usage:
#     ./run_hyperparam_sweep_dst.sh                       # both variants, all modes
#     ./run_hyperparam_sweep_dst.sh --modes docs          # single mode
#     TAUS="0.72,0.85" ./run_hyperparam_sweep_dst.sh      # narrow tau sweep
#
# Knobs (env or CLI):
#     MODES        default "docs gold answer"
#     TAUS         default "0.60,0.65,0.70,0.75,0.80,0.85"
#     GAMMAS       default "1.0,1.2,1.5,2.0"
#     POWERS       default "2,4"
#     EPSILONS     default "0.0,0.05,0.10"
#     RESCORED_ROOT   default results/scores_averitec_baseline_rescored_indirect
#     GBF_ROOT     default results/scores_averitec_v2/gpt_dst_fresh
#     BASE_OUT     default results/scores_averitec_baseline_hyperparam_sweep

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

RESCORED_ROOT="${RESCORED_ROOT:-${REPO_ROOT}/results/scores_averitec_baseline_rescored_indirect}"
GBF_ROOT="${GBF_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
BASE_OUT="${BASE_OUT:-${REPO_ROOT}/results/scores_averitec_baseline_hyperparam_sweep}"

MODES_INPUT="${MODES:-docs gold answer}"
TAUS="${TAUS:-0.60,0.65,0.70,0.75,0.80,0.85}"
GAMMAS="${GAMMAS:-1.0,1.2,1.5,2.0}"
POWERS="${POWERS:-2,4}"
EPSILONS="${EPSILONS:-0.0,0.05,0.10}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)    MODES_INPUT="${2:-}"; shift 2 ;;
    --taus)     TAUS="${2:-}"; shift 2 ;;
    --gammas)   GAMMAS="${2:-}"; shift 2 ;;
    --powers)   POWERS="${2:-}"; shift 2 ;;
    --epsilons) EPSILONS="${2:-}"; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

MODES_INPUT="$(echo "$MODES_INPUT" | tr ',' ' ')"

echo "Configuration:"
echo "  RESCORED_ROOT = $RESCORED_ROOT"
echo "  GBF_ROOT      = $GBF_ROOT"
echo "  BASE_OUT      = $BASE_OUT"
echo "  MODES         = $MODES_INPUT"
echo "  TAUS          = $TAUS"
echo "  GAMMAS        = $GAMMAS"
echo "  POWERS        = $POWERS"
echo "  EPSILONS      = $EPSILONS"
echo

cd "$REPO_ROOT"
mkdir -p "$BASE_OUT"

for MODE in $MODES_INPUT; do
  case "$MODE" in docs|gold|answer) ;; *) echo "SKIP $MODE"; continue ;; esac
  SCORED="${RESCORED_ROOT}/${MODE}/scored_triples_${MODE}.csv"
  GBF_CSV="$(ls -1t "${GBF_ROOT}"/kg_comparison_result_${MODE}_dst_*.csv 2>/dev/null | head -n1 || true)"
  MODE_OUT="${BASE_OUT}/${MODE}"

  echo "############################################################"
  echo "###  MODE: $MODE"
  echo "############################################################"
  [[ -f "$SCORED"  ]] || { echo "SKIP $MODE: missing $SCORED"; continue; }
  [[ -n "$GBF_CSV" ]] || { echo "SKIP $MODE: no GBF CSV"; continue; }

  echo "=== Sweep 1/2: Pure DST (no Vanilla-LLM fallback) ==="
  python3 "$SCRIPT_DIR/hyperparam_sweep_dst.py" \
      --scored-triples "$SCORED" \
      --gbf-csv        "$GBF_CSV" \
      --mode           "$MODE" \
      --output-dir     "$MODE_OUT" \
      --taus           "$TAUS" \
      --gammas         "$GAMMAS" \
      --powers         "$POWERS" \
      --epsilons       "$EPSILONS"

  echo
  echo "=== Sweep 2/2: Hybrid (with Vanilla-LLM fallback) ==="
  python3 "$SCRIPT_DIR/hyperparam_sweep_dst.py" \
      --scored-triples "$SCORED" \
      --gbf-csv        "$GBF_CSV" \
      --mode           "$MODE" \
      --output-dir     "$MODE_OUT" \
      --taus           "$TAUS" \
      --gammas         "$GAMMAS" \
      --powers         "$POWERS" \
      --epsilons       "$EPSILONS" \
      --use-hybrid-fallback
  echo
done

echo "Done. Outputs under: $BASE_OUT"
