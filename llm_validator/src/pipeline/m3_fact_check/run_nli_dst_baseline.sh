#!/bin/bash
# run_nli_dst_baseline.sh
# ----------------------
# NLI-DST baseline: off-the-shelf entailment model (DeBERTa-v3-large-mnli-fever
# by default) as the atomic scorer, feeding directly into Yager combination.
#
# Emits TWO systems per dataset:
#   - Pure NLI-DST     (arg-max on root BBAs after Yager)
#   - Hybrid NLI-DST   (Vanilla-LLM fallback on abstention — matches
#                       paper's LLM_H-GBF-DST-Hybrid convention)
#
# Compared against the paper's:
#   - Vanilla-LLM              (from same primary DST CSV, without_kg_verdict)
#   - Pure H-GBF-DST-4axis     (4-axis LLM → L2 BBA → Yager)
#   - LLM_H-GBF-DST-Hybrid     (4-axis LLM → L2 BBA → Yager → LLM fallback)
#
# Same downstream Yager machinery in NLI-DST as in H-GBF-DST — the only
# difference is the atomic BBA construction (NLI probs directly vs 4-axis
# LLM + L2 transformation). Isolates the atomic-scorer choice from the
# fusion algorithm.
#
# Usage:
#     ./run_nli_dst_baseline.sh                       # all four datasets
#     ./run_nli_dst_baseline.sh --modes gold          # single mode
#     MAX_CLAIMS=20 ./run_nli_dst_baseline.sh --modes gold  # validation
#
# Env knobs:
#     REPO_ROOT             derived
#     NLI_MODEL             default: DeBERTa-v3-large-mnli-fever-anli-ling-wanli
#     DEVICE                default: auto (cuda/mps/cpu)
#     BATCH_SIZE            default: 16
#     NEI_GAMMA             default: 1.0
#     MAX_TRIPLES_PER_CLAIM default: 30
#     MAX_CLAIMS            default: 0 (all)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"

NLI_MODEL="${NLI_MODEL:-MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli}"
DEVICE="${DEVICE:-}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NEI_GAMMA="${NEI_GAMMA:-1.0}"
MAX_TRIPLES_PER_CLAIM="${MAX_TRIPLES_PER_CLAIM:-30}"
MAX_CLAIMS="${MAX_CLAIMS:-0}"
DEBUG_SAMPLES="${DEBUG_SAMPLES:-3}"

MODES_INPUT="${MODES:-docs gold answer pubhealth}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)                MODES_INPUT="${2:-}";              shift 2 ;;
    --nli-model)            NLI_MODEL="${2:-}";                shift 2 ;;
    --device)               DEVICE="${2:-}";                   shift 2 ;;
    --batch-size)           BATCH_SIZE="${2:-}";               shift 2 ;;
    --nei-gamma)            NEI_GAMMA="${2:-}";                shift 2 ;;
    --max-triples-per-claim) MAX_TRIPLES_PER_CLAIM="${2:-}";   shift 2 ;;
    --max-claims)           MAX_CLAIMS="${2:-}";               shift 2 ;;
    --debug-samples)        DEBUG_SAMPLES="${2:-}";            shift 2 ;;
    -h|--help)
      grep -E "^# " "$0" | sed 's/^# //'
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

read -r -a MODES <<< "$MODES_INPUT"
echo "[nli-dst] modes: ${MODES[*]}"
echo "[nli-dst] nli-model: $NLI_MODEL"
echo "[nli-dst] device: ${DEVICE:-auto}   batch-size: $BATCH_SIZE"
echo "[nli-dst] nei-gamma: $NEI_GAMMA   max-triples: $MAX_TRIPLES_PER_CLAIM   max-claims: $MAX_CLAIMS"

BASE_OUT="${REPO_ROOT}/results/nli_dst_baseline"
mkdir -p "$BASE_OUT"

get_scored_triples() {
  local mode="$1"
  case "$mode" in
    docs|gold|answer)
      echo "${REPO_ROOT}/results/scores_averitec_thr060/${mode}/scored_triples_${mode}_4axis.csv"
      ;;
    pubhealth)
      echo "${REPO_ROOT}/results/scores_averitec_thr060/pubhealth/scored_triples_pubhealth_4axis.csv"
      ;;
    *) echo "" ;;
  esac
}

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
  echo "[nli-dst] Running mode: $mode"
  echo "==============================================================="

  ST="$(get_scored_triples "$mode")"
  GBF="$(get_gbf_csv "$mode")"

  if [[ ! -f "$ST" ]]; then
    echo "  SKIP: scored triples not found: $ST" >&2
    continue
  fi
  if [[ -z "$GBF" || ! -f "$GBF" ]]; then
    echo "  SKIP: primary DST CSV not found for $mode" >&2
    continue
  fi

  OUT="${BASE_OUT}/${mode}"
  mkdir -p "$OUT"
  CACHE="${OUT}/nli_cache_${mode}.json"

  echo "  scored-triples: $ST"
  echo "  gbf-csv:        $GBF"
  echo "  output-dir:     $OUT"
  echo "  cache-file:     $CACHE"

  EXTRA_ARGS=()
  [[ -n "$DEVICE" ]] && EXTRA_ARGS+=(--device "$DEVICE")

  python "${SCRIPT_DIR}/nli_dst_baseline.py" \
    --scored-triples         "$ST" \
    --gbf-csv                "$GBF" \
    --mode                   "$mode" \
    --output-dir             "$OUT" \
    --nli-model              "$NLI_MODEL" \
    --batch-size             "$BATCH_SIZE" \
    --nei-gamma              "$NEI_GAMMA" \
    --max-triples-per-claim  "$MAX_TRIPLES_PER_CLAIM" \
    --max-claims             "$MAX_CLAIMS" \
    --cache-file             "$CACHE" \
    --debug-samples          "$DEBUG_SAMPLES" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

done

echo
echo "==============================================================="
echo "[nli-dst] All modes complete. Results at: ${BASE_OUT}/<mode>/"
echo "==============================================================="
