#!/bin/bash
# run_faiss_rag_baseline.sh
# ------------------------
# Conventional dense-retrieval RAG baseline (QwenFaissRAG + FAISS) across
# four datasets: AVeriTeC docs/gold/answer and PubHealth.
#
# For each dataset:
#   - AVeriTeC modes use the `answer` column from the primary DST CSV
#     as the per-claim evidence text (chunked + indexed by FAISS)
#   - PubHealth uses the main_text column from data/PUBHEALTH/test.tsv
#
# LLM verdict prompt is IDENTICAL to LLM-as-judge (verify_with_kg_direct)
# up to substitution {formatted_triples} → {retrieved_chunks}, so the row
# is fair to compare against Vanilla-LLM / LLM-as-judge / H-GBF-DST.
#
# Usage:
#     ./run_faiss_rag_baseline.sh                       # all four
#     ./run_faiss_rag_baseline.sh --modes gold          # single
#     MAX_CLAIMS=20 ./run_faiss_rag_baseline.sh --modes gold   # validation
#
# Env knobs:
#     REPO_ROOT              default: derived
#     LLM_MODEL              default: gpt-4.1
#     EMBEDDING_MODEL        default: all-MiniLM-L6-v2
#     CHUNK_SIZE             default: 256
#     CHUNK_OVERLAP          default: 64
#     TOP_K                  default: 5
#     MAX_CLAIMS             default: 0 (all)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"

LLM_MODEL="${LLM_MODEL:-gpt-4.1}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-all-MiniLM-L6-v2}"
CHUNK_SIZE="${CHUNK_SIZE:-256}"
CHUNK_OVERLAP="${CHUNK_OVERLAP:-64}"
TOP_K="${TOP_K:-5}"
MAX_CLAIMS="${MAX_CLAIMS:-0}"
DEBUG_SAMPLES="${DEBUG_SAMPLES:-3}"

MODES_INPUT="${MODES:-docs gold answer pubhealth}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)              MODES_INPUT="${2:-}";       shift 2 ;;
    --llm-model)          LLM_MODEL="${2:-}";         shift 2 ;;
    --embedding-model)    EMBEDDING_MODEL="${2:-}";   shift 2 ;;
    --chunk-size)         CHUNK_SIZE="${2:-}";        shift 2 ;;
    --chunk-overlap)      CHUNK_OVERLAP="${2:-}";     shift 2 ;;
    --top-k)              TOP_K="${2:-}";             shift 2 ;;
    --max-claims)         MAX_CLAIMS="${2:-}";        shift 2 ;;
    --debug-samples)      DEBUG_SAMPLES="${2:-}";     shift 2 ;;
    -h|--help)
      grep -E "^# " "$0" | sed 's/^# //'
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1 ;;
  esac
done

read -r -a MODES <<< "$MODES_INPUT"
echo "[faiss-rag] modes: ${MODES[*]}"
echo "[faiss-rag] llm-model: $LLM_MODEL"
echo "[faiss-rag] embedding-model: $EMBEDDING_MODEL"
echo "[faiss-rag] chunk_size=$CHUNK_SIZE  overlap=$CHUNK_OVERLAP  top_k=$TOP_K"
echo "[faiss-rag] max-claims: $MAX_CLAIMS"

BASE_OUT="${REPO_ROOT}/results/faiss_rag_baseline"
mkdir -p "$BASE_OUT"

get_gbf_csv() {
  local mode="$1"
  case "$mode" in
    docs|gold|answer)
      ls -t "${REPO_ROOT}/results/scores_averitec_thr060/${mode}/kg_comparison_result_${mode}_dst_"*.csv 2>/dev/null | head -1
      ;;
    pubhealth)
      ls -t "${REPO_ROOT}/results/scores_averitec_thr060/pubhealth/kg_comparison_result_docs_dst_"*.csv 2>/dev/null | head -1
      ;;
    *) echo "" ;;
  esac
}

for mode in "${MODES[@]}"; do
  echo
  echo "==============================================================="
  echo "[faiss-rag] Running mode: $mode"
  echo "==============================================================="

  GBF_CSV="$(get_gbf_csv "$mode")"
  if [[ -z "$GBF_CSV" || ! -f "$GBF_CSV" ]]; then
    echo "  SKIP: primary DST CSV not found for $mode" >&2
    continue
  fi

  OUT_DIR="${BASE_OUT}/${mode}"
  mkdir -p "$OUT_DIR"
  CACHE_FILE="${OUT_DIR}/faiss_rag_cache_${mode}.json"

  echo "  gbf-csv:     $GBF_CSV"
  echo "  output-dir:  $OUT_DIR"
  echo "  cache-file:  $CACHE_FILE"

  EXTRA_ARGS=()
  if [[ "$mode" == "pubhealth" ]]; then
    EXTRA_ARGS+=(--pubhealth-tsv "${REPO_ROOT}/data/PUBHEALTH/test.tsv")
  fi

  python "${SCRIPT_DIR}/faiss_rag_baseline.py" \
    --gbf-csv          "$GBF_CSV" \
    --mode             "$mode" \
    --output-dir       "$OUT_DIR" \
    --embedding-model  "$EMBEDDING_MODEL" \
    --chunk-size       "$CHUNK_SIZE" \
    --chunk-overlap    "$CHUNK_OVERLAP" \
    --top-k            "$TOP_K" \
    --llm-model        "$LLM_MODEL" \
    --max-claims       "$MAX_CLAIMS" \
    --cache-file       "$CACHE_FILE" \
    --debug-samples    "$DEBUG_SAMPLES" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

done

echo
echo "==============================================================="
echo "[faiss-rag] All modes complete."
echo "Results at: ${BASE_OUT}/<mode>/"
echo "==============================================================="
