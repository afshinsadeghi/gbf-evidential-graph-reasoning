#!/bin/bash
# run_hgbf_dst.sh
# ---------------
# Driver for Hierarchical GBF-DST (H-GBF-DST) — the evidential-DAG
# generalisation of the paper's flat GBF pipeline.
#
# For each mode (docs, gold, answer):
#   1. Load rescored per-triple scores from
#        results/scores_averitec_baseline_rescored_indirect/<mode>/scored_triples_<mode>.csv
#   2. Load primary GBF result CSV from
#        results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_<mode>_dst_*.csv
#   3. For each claim: one LLM call identifies compound propositions,
#      the DAG is evaluated bottom-up (leaves → compounds → root).
#   4. Emit bootstrap-CI-compatible predictions plus per-claim DAG dumps
#      and metrics summary in results/graphical_GBF-DST/<mode>/.
#
# Usage:
#     ./run_hgbf_dst.sh                     # all modes
#     ./run_hgbf_dst.sh --modes gold        # single mode
#     MAX_CLAIMS=20 ./run_hgbf_dst.sh --modes gold   # small validation run
#
# Knobs (env or CLI):
#     MODES               default "docs gold answer"
#     RESCORED_ROOT       default results/scores_averitec_baseline_rescored_indirect
#     GBF_ROOT            default results/scores_averitec_v2/gpt_dst_fresh
#     CLAIMS_DIR          default data/kg_extraction_all_v2
#     BASE_OUT            default results/graphical_GBF-DST
#     LLM_MODEL           default gpt-4.1
#     MAX_CLAIMS          default 0 (all). Set to a small integer for validation runs.
#     MAX_TRIPLES_IN_PROMPT  default 30
#     DEBUG_SAMPLES       default 3 (raw LLM responses printed to stderr)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"

RESCORED_ROOT="${RESCORED_ROOT:-${REPO_ROOT}/results/scores_averitec_baseline_rescored_indirect}"
GBF_ROOT="${GBF_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
CLAIMS_DIR="${CLAIMS_DIR:-${REPO_ROOT}/data/kg_extraction_all_v2}"
BASE_OUT="${BASE_OUT:-${REPO_ROOT}/results/graphical_GBF-DST}"

MODES_INPUT="${MODES:-docs gold answer}"
LLM_MODEL="${LLM_MODEL:-gpt-4.1}"
MAX_CLAIMS="${MAX_CLAIMS:-0}"
MAX_TRIPLES_IN_PROMPT="${MAX_TRIPLES_IN_PROMPT:-30}"
DEBUG_SAMPLES="${DEBUG_SAMPLES:-3}"
ROOT_TOPK="${ROOT_TOPK:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)               MODES_INPUT="${2:-}";           shift 2 ;;
    --llm-model)           LLM_MODEL="${2:-}";             shift 2 ;;
    --max-claims)          MAX_CLAIMS="${2:-}";            shift 2 ;;
    --max-triples-in-prompt) MAX_TRIPLES_IN_PROMPT="${2:-}"; shift 2 ;;
    --claims-dir)          CLAIMS_DIR="${2:-}";            shift 2 ;;
    --rescored-root)       RESCORED_ROOT="${2:-}";         shift 2 ;;
    --gbf-root)            GBF_ROOT="${2:-}";              shift 2 ;;
    --base-out)            BASE_OUT="${2:-}";              shift 2 ;;
    --debug-samples)       DEBUG_SAMPLES="${2:-}";         shift 2 ;;
    --root-topk)           ROOT_TOPK="${2:-}";             shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

MODES_INPUT="$(echo "$MODES_INPUT" | tr ',' ' ')"

echo "Configuration:"
echo "  RESCORED_ROOT         = $RESCORED_ROOT"
echo "  GBF_ROOT              = $GBF_ROOT"
echo "  CLAIMS_DIR            = $CLAIMS_DIR"
echo "  BASE_OUT              = $BASE_OUT"
echo "  MODES                 = $MODES_INPUT"
echo "  LLM_MODEL             = $LLM_MODEL"
echo "  MAX_CLAIMS            = $MAX_CLAIMS (0 = all)"
echo "  MAX_TRIPLES_IN_PROMPT = $MAX_TRIPLES_IN_PROMPT"
echo "  ROOT_TOPK             = $ROOT_TOPK (0 = all sources)"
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
  [[ -d "$CLAIMS_DIR" ]] || { echo "SKIP $MODE: claims dir $CLAIMS_DIR missing"; continue; }

  python3 "$SCRIPT_DIR/run_hgbf_dst.py" \
      --scored-triples "$SCORED" \
      --gbf-csv        "$GBF_CSV" \
      --claims-dir     "$CLAIMS_DIR" \
      --mode           "$MODE" \
      --output-dir     "$MODE_OUT" \
      --llm-model      "$LLM_MODEL" \
      --max-claims     "$MAX_CLAIMS" \
      --max-triples-in-prompt "$MAX_TRIPLES_IN_PROMPT" \
      --debug-samples  "$DEBUG_SAMPLES" \
      --root-topk      "$ROOT_TOPK"
  echo
done

echo "Done. Outputs under: $BASE_OUT"
