#!/bin/bash
# run_l2_and_softmax_ablation.sh
# ------------------------------
# BBA-norm × combination-rule 2×2 ablation:
#
#            | Yager (K→ignorance)       | Softmax (L1 normalisation) |
#   L1 (lin) | GBF baseline (paper)       | L1-Softmax                 |
#   L2 (E²)  | L2-Yager                   | L2-Softmax                 |
#
# All four variants use the SAME (E_i, W_i) scored triples and the SAME
# redundancy-aware Shafer discounting layer — they differ only in
# (a) the BBA construction norm and (b) the DST combination rule.
# No LLM calls: fusion runs with --use-stored-scores on the cache we
# already produced in run_all_ablations.sh.
#
# Everything writes under a dedicated tree so this ablation never mixes
# with prior results:
#     results/scores_averitec_baseline_L2_softmax/
#       ├── L1_yager_<mode>/            (baseline reproduction)
#       ├── L2_yager_<mode>/            (the paper's core L2 experiment)
#       ├── L1_softmax_<mode>/          (softmax with the current L1 BBA)
#       ├── L2_softmax_<mode>/          (softmax with the L2 BBA)
#       └── bootstrap_ci_<mode>/        (all four vs. GBF-persisted + LLM-judge)
#
# Usage:
#     ./run_l2_and_softmax_ablation.sh
#     ./run_l2_and_softmax_ablation.sh --modes docs
#     N_RESAMPLES=1000 ./run_l2_and_softmax_ablation.sh
#
# Knobs:
#     MODES        default "docs gold answer"
#     N_RESAMPLES  bootstrap iterations; default 1000
#     SEED         RNG seed; default 42
#     SCORES_ROOT  results/scores_averitec_v2/gpt_dst_fresh by default
#     LLM_JUDGE_ROOT  results/scores_averitec_v2/gpt_llm by default
#     BASE_OUT     results/scores_averitec_baseline_L2_softmax by default

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

SCORES_ROOT="${SCORES_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
LLM_JUDGE_ROOT="${LLM_JUDGE_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_llm}"
BASE_OUT="${BASE_OUT:-${REPO_ROOT}/results/scores_averitec_baseline_L2_softmax}"

MODES_INPUT="${MODES:-docs gold answer}"
N_RESAMPLES="${N_RESAMPLES:-1000}"
SEED="${SEED:-42}"

CONFIG_DOCS="${CONFIG_DOCS:-$SCRIPT_DIR/kg_comparison_config.yaml}"
CONFIG_GOLD="${CONFIG_GOLD:-$SCRIPT_DIR/kg_comparison_config_gold.yaml}"
CONFIG_ANSWER="${CONFIG_ANSWER:-$SCRIPT_DIR/kg_comparison_config_answer.yaml}"

config_for_mode() {
  case "$1" in
    docs)   echo "$CONFIG_DOCS" ;;
    gold)   echo "$CONFIG_GOLD" ;;
    answer) echo "$CONFIG_ANSWER" ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)       MODES_INPUT="${2:-}"; shift 2 ;;
    --n-resamples) N_RESAMPLES="${2:-}"; shift 2 ;;
    --seed)        SEED="${2:-}";        shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

MODES_INPUT="$(echo "$MODES_INPUT" | tr ',' ' ')"

echo "Configuration:"
echo "  REPO_ROOT      = $REPO_ROOT"
echo "  SCORES_ROOT    = $SCORES_ROOT"
echo "  LLM_JUDGE_ROOT = $LLM_JUDGE_ROOT"
echo "  BASE_OUT       = $BASE_OUT"
echo "  MODES          = $MODES_INPUT"
echo "  N_RESAMPLES    = $N_RESAMPLES"
echo "  SEED           = $SEED"
echo

cd "$REPO_ROOT"
mkdir -p "$BASE_OUT"

relpath() { python3 -c "import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))" "$1" "$REPO_ROOT"; }

any_ran=0
for MODE in $MODES_INPUT; do
  case "$MODE" in docs|gold|answer) ;; *) echo "SKIP mode=$MODE: unknown"; continue ;; esac
  CONFIG="$(config_for_mode "$MODE")"
  SCORED="${SCORES_ROOT}/scored_triples_${MODE}.csv"
  GBF_ABS="$(ls -1t "${SCORES_ROOT}"/kg_comparison_result_${MODE}_dst_*.csv 2>/dev/null | head -n1 || true)"
  LLM_ABS="$(ls -1t "${LLM_JUDGE_ROOT}"/kg_comparison_result_${MODE}_llm_direct_*.csv 2>/dev/null | head -n1 || true)"

  echo "############################################################"
  echo "###  MODE: $MODE"
  echo "############################################################"
  if [[ ! -f "$SCORED" ]]; then
    echo "SKIP mode=$MODE: missing $SCORED"; continue
  fi
  echo "Scored triples : $SCORED"
  [[ -n "$GBF_ABS" ]] && echo "GBF result CSV : $GBF_ABS"
  [[ -n "$LLM_ABS" ]] && echo "LLM-judge CSV  : $LLM_ABS"

  # ---------------- [A] Refuse the 2×2 grid post-hoc, no LLM calls ----------------
  # l2_norm_refusion.py reads the cached (E, W) scores from $SCORED, runs the
  # {L1,L2}×{Yager,Softmax} fusion grid as pure math, and emits four result
  # CSVs into $MODE_OUT. No LLM calls, no Shafer discounting (Qwen dependency
  # avoided). ~10 seconds per mode. compare_with_answer's LLM cost was ~$8-10
  # for the full pipeline — this path spends $0.
  MODE_OUT="${BASE_OUT}/${MODE}"
  echo
  echo "=== [A] Refusing 2x2 grid {L1,L2}x{Yager,Softmax} (mode=$MODE, no LLM) ==="
  python3 "$SCRIPT_DIR/l2_norm_refusion.py" \
      --scored-triples "$SCORED" \
      --gbf-csv        "$GBF_ABS" \
      --mode           "$MODE" \
      --output-dir     "$MODE_OUT"

  # ---------------- [B] Bootstrap CI over all four variants + external baselines ----------------
  BOOT_OUT="${BASE_OUT}/bootstrap_ci_${MODE}"
  mkdir -p "$BOOT_OUT"
  PAIRS_FILE="${BOOT_OUT}/pairs.txt"

  pick_variant() {
    # $1 = variant slug (l1_yager|l2_yager|l1_softmax|l2_softmax). Returns
    # newest matching CSV in $MODE_OUT, relative to REPO_ROOT.
    local abs="$(ls -1t "$MODE_OUT"/kg_comparison_result_${MODE}_${1}_refused_*.csv 2>/dev/null | head -n1 || true)"
    [[ -n "$abs" ]] && relpath "$abs" || echo ""
  }
  L1Y="$(pick_variant l1_yager)"
  L2Y="$(pick_variant l2_yager)"
  L1S="$(pick_variant l1_softmax)"
  L2S="$(pick_variant l2_softmax)"
  GBF_REL=""; [[ -n "$GBF_ABS" ]] && GBF_REL="$(relpath "$GBF_ABS")"
  LLM_REL=""; [[ -n "$LLM_ABS" ]] && LLM_REL="$(relpath "$LLM_ABS")"

  {
    echo "# Auto-generated by run_l2_and_softmax_ablation.sh"
    echo "# Paths RELATIVE to REPO_ROOT. Tab-separated."
    echo
    echo "# ======= MODE: $MODE — the 2x2 headline (norm x rule) ======="
    printf "%s\t%s\t%s\t%s\n" "L2-Yager ($MODE)"    "$L2Y" "L1-Yager ($MODE)"    "$L1Y"
    printf "%s\t%s\t%s\t%s\n" "L1-Softmax ($MODE)"  "$L1S" "L1-Yager ($MODE)"    "$L1Y"
    printf "%s\t%s\t%s\t%s\n" "L2-Softmax ($MODE)"  "$L2S" "L1-Yager ($MODE)"    "$L1Y"
    printf "%s\t%s\t%s\t%s\n" "L2-Yager ($MODE)"    "$L2Y" "L2-Softmax ($MODE)"  "$L2S"
    printf "%s\t%s\t%s\t%s\n" "L2-Yager ($MODE)"    "$L2Y" "L1-Softmax ($MODE)"  "$L1S"
    echo
    echo "# ======= MODE: $MODE — sanity vs persisted GBF (with_discounting L1-Yager) ======="
    [[ -n "$GBF_REL" ]] && printf "%s\t%s\t%s\t%s\n" "L1-Yager ($MODE)" "$L1Y" "GBF-as-is ($MODE)" "$GBF_REL"
    [[ -n "$GBF_REL" ]] && printf "%s\t%s\t%s\t%s\n" "L2-Yager ($MODE)" "$L2Y" "GBF-as-is ($MODE)" "$GBF_REL"
    echo
    echo "# ======= MODE: $MODE — headline external comparators ======="
    [[ -n "$LLM_REL" ]] && printf "%s\t%s\t%s\t%s\n" "L2-Yager ($MODE)" "$L2Y" "LLM-as-judge ($MODE)" "$LLM_REL"
    [[ -n "$LLM_REL" ]] && printf "%s\t%s\t%s\t%s\n" "L2-Softmax ($MODE)" "$L2S" "LLM-as-judge ($MODE)" "$LLM_REL"
  } > "$PAIRS_FILE"

  n_pairs=$(grep -cE '^[A-Za-z]' "$PAIRS_FILE" || true)
  echo
  echo "Wrote $n_pairs pair(s) to $PAIRS_FILE"

  if [[ "$n_pairs" -gt 0 ]]; then
    echo
    echo "=== [B'] bootstrap_ci.py (mode=$MODE, n_resamples=$N_RESAMPLES) ==="
    python3 "$SCRIPT_DIR/bootstrap_ci.py" \
        --pairs       "$PAIRS_FILE" \
        --output-dir  "$BOOT_OUT" \
        --n-resamples "$N_RESAMPLES" \
        --seed        "$SEED"
  fi

  any_ran=1
  echo
done

if [[ $any_ran -eq 0 ]]; then
  echo "No modes ran." >&2; exit 1
fi

echo
echo "L1/L2 x Yager/Softmax ablation complete. Per-mode outputs:"
for MODE in $MODES_INPUT; do
  echo "  mode=$MODE:"
  for TAG in L1_yager L2_yager L1_softmax L2_softmax; do
    [[ -d "${BASE_OUT}/${TAG}_${MODE}" ]] && echo "    ${TAG} → ${BASE_OUT}/${TAG}_${MODE}/"
  done
  echo "    bootstrap CI → ${BASE_OUT}/bootstrap_ci_${MODE}/"
done
