#!/bin/bash
# run_cluster_aggregation_sweep.sh
# --------------------------------
# Ablation over CLUSTER AGGREGATION POLICIES — the paper's default is
# "representative" (argmax |E|*W within cluster). This script tests four
# alternatives on the same tau_sim=0.72, L2 BBA, Yager combination
# pipeline:
#
#   representative  (baseline)  ← what the paper currently uses
#   sum_cap                     ← cumulative L2 mass, capped at 1
#   weighted_mean               ← weighted mean of (E, W) within cluster
#   max_polarity                ← signed max |E|*W polarity + max(W)
#   mini_yager                  ← Yager-fuse within cluster before outer Yager
#
# Each policy is evaluated both alone (pure DST) and with Vanilla-LLM
# Hybrid fallback. No LLM calls.
#
# Output tree:
#   results/scores_averitec_baseline_cluster_aggregation_sweep/
#     ├── docs/cluster_aggregation_sweep_docs_tau0.72_<ts>.csv
#     ├── gold/ ...
#     └── answer/ ...
#
# Usage:
#     ./run_cluster_aggregation_sweep.sh                    # all modes at tau=0.72
#     ./run_cluster_aggregation_sweep.sh --modes docs       # single mode
#     TAU_SIM=0.80 ./run_cluster_aggregation_sweep.sh       # different tau
#
# Knobs:
#     MODES         default "docs gold answer"
#     TAU_SIM       default 0.72 (matches paper's default cluster threshold)
#     RESCORED_ROOT default results/scores_averitec_baseline_rescored_indirect
#     GBF_ROOT      default results/scores_averitec_v2/gpt_dst_fresh
#     BASE_OUT      default results/scores_averitec_baseline_cluster_aggregation_sweep

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

RESCORED_ROOT="${RESCORED_ROOT:-${REPO_ROOT}/results/scores_averitec_baseline_rescored_indirect}"
GBF_ROOT="${GBF_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
BASE_OUT="${BASE_OUT:-${REPO_ROOT}/results/scores_averitec_baseline_cluster_aggregation_sweep}"

MODES_INPUT="${MODES:-docs gold answer}"
TAU_SIM="${TAU_SIM:-0.72}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)   MODES_INPUT="${2:-}"; shift 2 ;;
    --tau-sim) TAU_SIM="${2:-}";     shift 2 ;;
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
echo "  TAU_SIM       = $TAU_SIM"
echo

cd "$REPO_ROOT"
mkdir -p "$BASE_OUT"

for MODE in $MODES_INPUT; do
  case "$MODE" in docs|gold|answer) ;; *) echo "SKIP $MODE"; continue ;; esac
  SCORED="${RESCORED_ROOT}/${MODE}/scored_triples_${MODE}.csv"
  GBF_CSV="$(ls -1t "${GBF_ROOT}"/kg_comparison_result_${MODE}_dst_*.csv 2>/dev/null | head -n1 || true)"
  MODE_OUT="${BASE_OUT}/${MODE}"

  echo "############################################################"
  echo "###  MODE: $MODE  (tau_sim=$TAU_SIM)"
  echo "############################################################"
  [[ -f "$SCORED"  ]] || { echo "SKIP $MODE: missing $SCORED"; continue; }
  [[ -n "$GBF_CSV" ]] || { echo "SKIP $MODE: no GBF CSV"; continue; }

  python3 "$SCRIPT_DIR/cluster_aggregation_sweep.py" \
      --scored-triples "$SCORED" \
      --gbf-csv        "$GBF_CSV" \
      --mode           "$MODE" \
      --output-dir     "$MODE_OUT" \
      --tau-sim        "$TAU_SIM"
  echo
done

echo "Done. Outputs under: $BASE_OUT"
