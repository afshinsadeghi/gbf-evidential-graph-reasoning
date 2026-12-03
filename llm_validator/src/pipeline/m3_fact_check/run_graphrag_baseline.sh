#!/bin/bash
# run_graphrag_baseline.sh
# ------------------------
# GraphRAG-Adapted-Summary baseline sweep across four datasets:
#   docs, gold, answer (AVeriTeC), and pubhealth.
#
# For each dataset:
#   (1) Loads scored triples (already 4-axis, cached upstream)
#   (2) Loads the primary DST CSV (for claim text + human_verdict + Vanilla-LLM baseline)
#   (3) Runs graphrag_summary_baseline.py to produce per-claim community
#       summaries and verdicts
#   (4) Writes predictions CSV + metrics report per dataset
#
# The GraphRAG baseline is the Edge et al. (2024) community-summary prompt
# adapted to our per-claim retrieval — map-reduce and Leiden community
# detection are omitted as they do not apply to the per-claim setting (see
# graphrag_summary_baseline.py docstring for rationale).
#
# Usage:
#     ./run_graphrag_baseline.sh                       # all four datasets
#     ./run_graphrag_baseline.sh --modes gold          # single mode
#     ./run_graphrag_baseline.sh --modes "gold answer" # two modes
#     MAX_CLAIMS=10 ./run_graphrag_baseline.sh --modes gold   # validation
#
# Environment knobs:
#     REPO_ROOT               default: derived from script location
#     LLM_MODEL               default: gpt-4.1
#     MAX_CLAIMS              default: 0 (all)
#     MAX_TRIPLES_IN_PROMPT   default: 30
#     MAX_SUMMARY_WORDS       default: 200

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"

LLM_MODEL="${LLM_MODEL:-gpt-4.1}"
MAX_CLAIMS="${MAX_CLAIMS:-0}"
MAX_TRIPLES_IN_PROMPT="${MAX_TRIPLES_IN_PROMPT:-30}"
MAX_SUMMARY_WORDS="${MAX_SUMMARY_WORDS:-200}"
DEBUG_SAMPLES="${DEBUG_SAMPLES:-3}"

MODES_INPUT="${MODES:-docs gold answer pubhealth}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)              MODES_INPUT="${2:-}";              shift 2 ;;
    --llm-model)          LLM_MODEL="${2:-}";                shift 2 ;;
    --max-claims)         MAX_CLAIMS="${2:-}";               shift 2 ;;
    --max-triples-in-prompt) MAX_TRIPLES_IN_PROMPT="${2:-}"; shift 2 ;;
    --max-summary-words)  MAX_SUMMARY_WORDS="${2:-}";        shift 2 ;;
    --debug-samples)      DEBUG_SAMPLES="${2:-}";            shift 2 ;;
    -h|--help)
      grep -E "^# " "$0" | sed 's/^# //'
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Use --help for usage." >&2
      exit 1 ;;
  esac
done

read -r -a MODES <<< "$MODES_INPUT"
echo "[graphrag-baseline] modes: ${MODES[*]}"
echo "[graphrag-baseline] llm-model: $LLM_MODEL"
echo "[graphrag-baseline] max-claims: $MAX_CLAIMS  max-triples: $MAX_TRIPLES_IN_PROMPT  max-summary-words: $MAX_SUMMARY_WORDS"

BASE_OUT="${REPO_ROOT}/results/graphrag_baseline"
mkdir -p "$BASE_OUT"

# Per-mode input paths ------------------------------------------------------
# scored_triples: where the 4-axis triple scores live
# gbf_csv:        primary DST CSV (contains claim text + gold + Vanilla baseline)
# The pubhealth pipeline uses "docs" as the internal mode label — mirror that
# convention when calling the underlying python script.

get_scored_triples_path() {
  local mode="$1"
  case "$mode" in
    docs|gold|answer)
      echo "${REPO_ROOT}/results/scores_averitec_thr060/${mode}/scored_triples_${mode}_4axis.csv"
      ;;
    pubhealth)
      echo "${REPO_ROOT}/results/scores_averitec_thr060/pubhealth/scored_triples_pubhealth_4axis.csv"
      ;;
    *)
      echo "" ;;
  esac
}

get_gbf_csv_path() {
  local mode="$1"
  case "$mode" in
    docs|gold|answer)
      # Pick the most recent primary DST CSV in the mode subdirectory
      ls -t "${REPO_ROOT}/results/scores_averitec_thr060/${mode}/kg_comparison_result_${mode}_dst_"*.csv 2>/dev/null | head -1
      ;;
    pubhealth)
      ls -t "${REPO_ROOT}/results/scores_averitec_thr060/pubhealth/kg_comparison_result_docs_dst_"*.csv 2>/dev/null | head -1
      ;;
    *)
      echo "" ;;
  esac
}

get_claims_dir() {
  local mode="$1"
  case "$mode" in
    docs|gold|answer)
      echo "${REPO_ROOT}/data/kg_extraction_all_v2"
      ;;
    pubhealth)
      # Best-effort — the gbf_csv already carries the 'claim' column
      # for pubhealth, so this fallback is often unused.
      echo "${REPO_ROOT}/data/paper_v2_out_kg_pubhealth_emb_thr060"
      ;;
    *)
      echo "" ;;
  esac
}

get_internal_mode() {
  # graphrag_summary_baseline.py accepts any string for --mode (used only for
  # output filenames); we use the dataset name directly.
  echo "$1"
}

# ---------------------------------------------------------------------------

for mode in "${MODES[@]}"; do
  echo
  echo "==============================================================="
  echo "[graphrag-baseline] Running mode: $mode"
  echo "==============================================================="

  SCORED_TRIPLES="$(get_scored_triples_path "$mode")"
  GBF_CSV="$(get_gbf_csv_path "$mode")"
  CLAIMS_DIR="$(get_claims_dir "$mode")"
  INTERNAL_MODE="$(get_internal_mode "$mode")"

  if [[ -z "$SCORED_TRIPLES" || ! -f "$SCORED_TRIPLES" ]]; then
    echo "  SKIP: scored_triples not found for $mode: $SCORED_TRIPLES" >&2
    continue
  fi
  if [[ -z "$GBF_CSV" || ! -f "$GBF_CSV" ]]; then
    echo "  SKIP: primary GBF CSV not found for $mode: $GBF_CSV" >&2
    continue
  fi

  OUT_DIR="${BASE_OUT}/${mode}_thr060_4axis"
  mkdir -p "$OUT_DIR"

  CACHE_FILE="${OUT_DIR}/graphrag_summary_cache_${mode}.json"

  echo "  scored-triples: $SCORED_TRIPLES"
  echo "  gbf-csv:        $GBF_CSV"
  echo "  claims-dir:     $CLAIMS_DIR"
  echo "  output-dir:     $OUT_DIR"
  echo "  cache-file:     $CACHE_FILE"

  python "${SCRIPT_DIR}/graphrag_summary_baseline.py" \
    --scored-triples       "$SCORED_TRIPLES" \
    --gbf-csv              "$GBF_CSV" \
    --claims-dir           "$CLAIMS_DIR" \
    --mode                 "$INTERNAL_MODE" \
    --output-dir           "$OUT_DIR" \
    --llm-model            "$LLM_MODEL" \
    --max-claims           "$MAX_CLAIMS" \
    --max-triples-in-prompt "$MAX_TRIPLES_IN_PROMPT" \
    --max-summary-words    "$MAX_SUMMARY_WORDS" \
    --cache-file           "$CACHE_FILE" \
    --debug-samples        "$DEBUG_SAMPLES"

done

echo
echo "==============================================================="
echo "[graphrag-baseline] All modes complete."
echo "Results at: ${BASE_OUT}/<mode>_thr060_4axis/"
echo "==============================================================="
