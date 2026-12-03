#!/bin/bash
# run_second_pass_rescoring.sh
# ----------------------------
# Two-stage LLM scoring:
#   [A] Second-pass LLM re-scoring targeted at INDIRECT (|E|=1) polar
#       triples only. E=±2 and E=0 rows are copied unchanged. The new
#       prompt distinguishes DIRECTLY_SUPPORTS / DIRECTLY_REFUTES /
#       INDIRECT_STAYS / TOPICAL_ONLY (four-way), with TOPICAL_ONLY
#       mapping to (E=0, W=0) to kill Yager's mass contribution.
#
#   [B] Downstream re-fusion of the rescored triples through the
#       Qwen-CD-Hybrid pipeline (l2_norm_refusion + qwen cluster-dedup +
#       Vanilla-LLM fallback + λ sweep), same as run_qwen_cluster_dedup
#       but pointed at the rescored triples.
#
# Cost estimate: ~$2-4 LLM per mode for step [A]; step [B] is free
# (pure math). The rescored triples cache decisions so reruns are near-
# instant.
#
# Output tree (dedicated to this experiment):
#   results/scores_averitec_baseline_rescored_indirect/
#     ├── <mode>/scored_triples_<mode>.csv        (rescored triples)
#     └── second_pass_cache_<mode>.json            (LLM decision cache)
#
#   results/scores_averitec_baseline_qwen_cluster_dedup_rescored/
#     ├── <mode>/...                                (refused CSVs)
#     ├── bootstrap_ci_<mode>/                      (paired CIs)
#     └── retrieval_quality_sweep_<mode>/           (λ sweep)
#
# Usage:
#     ./run_second_pass_rescoring.sh                # all modes
#     ./run_second_pass_rescoring.sh --modes docs   # single mode
#
# Knobs:
#     MODES         default "docs gold answer"
#     TAU_SIM       Qwen-CD cluster threshold; default 0.72
#     N_RESAMPLES   bootstrap iterations; default 1000
#     LAMBDAS       λ grid; default "0.0,0.10,0.20,0.35,0.45"
#     CLAIMS_DIR    location of claim_<id>.txt files;
#                   default data/kg_extraction_all_v2
#     SCORES_ROOT   primary scored_triples location;
#                   default results/scores_averitec_v2/gpt_dst_fresh
#     BASE_OUT_RESCORE  where rescored triples go;
#                   default results/scores_averitec_baseline_rescored_indirect
#     BASE_OUT_REFUSION  where refused/CI/sweep outputs go;
#                   default results/scores_averitec_baseline_qwen_cluster_dedup_rescored

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

CLAIMS_DIR="${CLAIMS_DIR:-${REPO_ROOT}/data/kg_extraction_all_v2}"
SCORES_ROOT="${SCORES_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
BASE_OUT_RESCORE="${BASE_OUT_RESCORE:-${REPO_ROOT}/results/scores_averitec_baseline_rescored_indirect}"
BASE_OUT_REFUSION="${BASE_OUT_REFUSION:-${REPO_ROOT}/results/scores_averitec_baseline_qwen_cluster_dedup_rescored}"

MODES_INPUT="${MODES:-docs gold answer}"
TAU_SIM="${TAU_SIM:-0.72}"
N_RESAMPLES="${N_RESAMPLES:-1000}"
LAMBDAS="${LAMBDAS:-0.0,0.10,0.20,0.35,0.45}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)       MODES_INPUT="${2:-}"; shift 2 ;;
    --tau-sim)     TAU_SIM="${2:-}";     shift 2 ;;
    --n-resamples) N_RESAMPLES="${2:-}"; shift 2 ;;
    --lambdas)     LAMBDAS="${2:-}";     shift 2 ;;
    --claims-dir)  CLAIMS_DIR="${2:-}";  shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

MODES_INPUT="$(echo "$MODES_INPUT" | tr ',' ' ')"

echo "Configuration:"
echo "  CLAIMS_DIR        = $CLAIMS_DIR"
echo "  SCORES_ROOT       = $SCORES_ROOT"
echo "  BASE_OUT_RESCORE  = $BASE_OUT_RESCORE"
echo "  BASE_OUT_REFUSION = $BASE_OUT_REFUSION"
echo "  MODES             = $MODES_INPUT"
echo "  TAU_SIM           = $TAU_SIM"
echo "  N_RESAMPLES       = $N_RESAMPLES"
echo "  LAMBDAS           = $LAMBDAS"
echo

cd "$REPO_ROOT"
mkdir -p "$BASE_OUT_RESCORE" "$BASE_OUT_REFUSION"

for MODE in $MODES_INPUT; do
  case "$MODE" in docs|gold|answer) ;; *) echo "SKIP $MODE"; continue ;; esac
  PRIMARY_SCORED="${SCORES_ROOT}/scored_triples_${MODE}.csv"
  GBF_ABS="$(ls -1t "${SCORES_ROOT}"/kg_comparison_result_${MODE}_dst_*.csv 2>/dev/null | head -n1 || true)"
  MODE_OUT_RESCORE="${BASE_OUT_RESCORE}/${MODE}"
  MODE_OUT_REFUSION="${BASE_OUT_REFUSION}/${MODE}"

  echo "############################################################"
  echo "###  MODE: $MODE"
  echo "############################################################"
  [[ -f "$PRIMARY_SCORED" ]] || { echo "SKIP $MODE: missing $PRIMARY_SCORED"; continue; }
  [[ -n "$GBF_ABS"        ]] || { echo "SKIP $MODE: no GBF result CSV"; continue; }

  # ---------- [A] Second-pass rescoring of |E|=1 rows ----------
  echo
  echo "=== [A] Second-pass LLM rescoring on indirect triples (mode=$MODE) ==="
  python3 "$SCRIPT_DIR/second_pass_indirect_rescorer.py" \
      --scored-triples "$PRIMARY_SCORED" \
      --claims-dir     "$CLAIMS_DIR" \
      --mode           "$MODE" \
      --output-dir     "$MODE_OUT_RESCORE"

  RESCORED_ABS="${MODE_OUT_RESCORE}/scored_triples_${MODE}.csv"
  [[ -f "$RESCORED_ABS" ]] || { echo "  ERROR: rescored CSV not produced"; continue; }

  # The downstream Qwen-CD-Hybrid script (run_qwen_cluster_dedup_ablation.sh)
  # expects SCORES_ROOT to contain BOTH the scored_triples CSV (which we
  # just wrote) AND the GBF result CSV (kg_comparison_result_<mode>_dst_*.csv),
  # which lives in the primary SCORES_ROOT. Copy/link it into MODE_OUT_RESCORE
  # so the downstream can find it. Symlink is cheap and keeps a single
  # source of truth for the GBF result.
  echo
  echo "  Linking GBF result CSV into rescored folder so downstream can find it..."
  for gbf_csv in "$SCORES_ROOT"/kg_comparison_result_${MODE}_dst_*.csv; do
    [[ -e "$gbf_csv" ]] || continue
    target="${MODE_OUT_RESCORE}/$(basename "$gbf_csv")"
    if [[ ! -e "$target" ]]; then
      ln -s "$gbf_csv" "$target" 2>/dev/null || cp "$gbf_csv" "$target"
    fi
  done

  # ---------- [B] Downstream Qwen-CD-Hybrid refusion + sweep ----------
  echo
  echo "=== [B] Qwen-CD-Hybrid refusion + λ sweep on rescored triples (mode=$MODE) ==="
  MODES="$MODE" \
    TAU_SIM="$TAU_SIM" \
    N_RESAMPLES="$N_RESAMPLES" \
    LAMBDAS="$LAMBDAS" \
    SCORES_ROOT="$MODE_OUT_RESCORE" \
    BASE_OUT="$BASE_OUT_REFUSION" \
    "$SCRIPT_DIR/run_qwen_cluster_dedup_ablation.sh" || \
      echo "  WARNING: downstream refusion failed for mode=$MODE"

  echo
done

echo "Done. Rescored triples under: $BASE_OUT_RESCORE"
echo "     Refused CSVs + CI + sweep under: $BASE_OUT_REFUSION"
