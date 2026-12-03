#!/bin/bash
# run_pairwise_and_sweep_NEI_only_conflicting_evidence.sh
# --------------------------------------------------------
# Post-hoc analysis pipeline for the "NEI-only-when-evidence-conflicts"
# reframe of GBF. Runs entirely on cached CSVs; no LLM calls.
#
# For each retrieval mode (docs, gold, answer) this script:
#   [A] Splits every persisted GBF NEI verdict into
#          nei_ignorance  (s_theta > K in undiscounted Yager → KG lacks
#                          evidence for/against the claim)
#          nei_conflict   (K > s_theta → KG evidence is contradictory)
#       and emits four "method" CSVs that plug into the existing
#       bootstrap_ci.py comparison stack:
#          * gbf_confident_only            (drops all NEI → selective accuracy)
#          * hybrid_all_nei_to_vanilla     (Proposal 1a: any NEI → LLM)
#          * hybrid_ignorance_to_vanilla   (Proposal 1b: only conflict stays NEI,
#                                           ignorance falls back to Vanilla-LLM)
#          * hybrid_ignorance_to_llmjudge  (same but LLM-as-judge on ignorance)
#   [B] Builds a mode-scoped pairs.txt including these new methods
#       alongside GBF, LLM-as-judge, Bayesian, Dempster, no-discount, and
#       Vanilla-LLM, then runs bootstrap_ci.py for paired CIs.
#   [C] Optionally runs sweep_retrieval_quality.py to check whether the
#       hybrid variants remain accurate as the retrieval-quality
#       threshold λ tightens.
#
# All output lives under a DEDICATED parent folder so this analysis
# never overwrites the standard ablation results:
#   results/scores_averitec_baseline_NEI_split/
#     ├── docs/     augmented + variant CSVs
#     ├── gold/     augmented + variant CSVs
#     ├── answer/   augmented + variant CSVs
#     ├── bootstrap_ci_<mode>/            pairs.txt + bootstrap_ci_<ts>.{csv,txt}
#     └── retrieval_quality_sweep_<mode>/ sweep_summary_<ts>.{csv,txt}
#
# Usage:
#     ./run_pairwise_and_sweep_NEI_only_conflicting_evidence.sh
#     ./run_pairwise_and_sweep_NEI_only_conflicting_evidence.sh --modes docs
#     MODES="docs answer" ./run_pairwise_and_sweep_NEI_only_conflicting_evidence.sh
#
# Env / CLI knobs (CLI wins > env > default):
#     MODES        space- or comma-separated modes; default "docs gold answer"
#     LAMBDAS      comma-separated λ grid; default "0.0,0.10,0.20,0.35"
#     N_RESAMPLES  bootstrap iterations; default 1000
#     SEED         RNG seed; default 42
#     SCORES_ROOT  where scored_triples_<mode>.csv + GBF result CSVs live;
#                  default results/scores_averitec_v2/gpt_dst_fresh
#     LLM_JUDGE_ROOT  where kg_comparison_result_<mode>_llm_direct_*.csv live;
#                     default results/scores_averitec_v2/gpt_llm
#     BASE_OUT     parent output folder;
#                  default results/scores_averitec_baseline_NEI_split
#     SKIP_SWEEP   set to "1" to skip the λ sweep step (bootstrap CI only)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

SCORES_ROOT="${SCORES_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
LLM_JUDGE_ROOT="${LLM_JUDGE_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_llm}"
BASE_OUT="${BASE_OUT:-${REPO_ROOT}/results/scores_averitec_baseline_NEI_split_v2_with_selective}"

MODES_INPUT="${MODES:-docs gold answer}"
LAMBDAS="${LAMBDAS:-0.0,0.10,0.20,0.35}"
N_RESAMPLES="${N_RESAMPLES:-1000}"
SEED="${SEED:-42}"
SKIP_SWEEP="${SKIP_SWEEP:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)       MODES_INPUT="${2:-}";  shift 2 ;;
    --lambdas)     LAMBDAS="${2:-}";      shift 2 ;;
    --n-resamples) N_RESAMPLES="${2:-}";  shift 2 ;;
    --seed)        SEED="${2:-}";         shift 2 ;;
    --skip-sweep)  SKIP_SWEEP="1";        shift 1 ;;
    --) shift; break ;;
    -h|--help)
      sed -n '2,55p' "${BASH_SOURCE[0]}"; exit 0 ;;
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
echo "  LAMBDAS        = $LAMBDAS"
echo "  N_RESAMPLES    = $N_RESAMPLES"
echo "  SEED           = $SEED"
echo "  SKIP_SWEEP     = $SKIP_SWEEP"
echo

cd "$REPO_ROOT"
mkdir -p "$BASE_OUT"

any_ran=0
for MODE in $MODES_INPUT; do
  case "$MODE" in
    docs|gold|answer) ;;
    *) echo "SKIP mode=$MODE: unknown (expected docs, gold, or answer)"; continue ;;
  esac

  SCORED="${SCORES_ROOT}/scored_triples_${MODE}.csv"
  # Latest GBF result CSV for this mode
  GBF_CSV="$(ls -1t "${SCORES_ROOT}"/kg_comparison_result_${MODE}_dst_*.csv 2>/dev/null | head -n1 || true)"
  LLM_CSV="$(ls -1t "${LLM_JUDGE_ROOT}"/kg_comparison_result_${MODE}_llm_direct_*.csv 2>/dev/null | head -n1 || true)"
  MODE_OUT="${BASE_OUT}/${MODE}"

  echo "############################################################"
  echo "###  MODE: $MODE"
  echo "############################################################"

  if [[ ! -f "$SCORED" ]]; then
    echo "SKIP mode=$MODE: missing $SCORED"
    echo "  Run: ./src/pipeline/m3_fact_check/run_all_ablations.sh --modes $MODE"
    continue
  fi
  if [[ -z "$GBF_CSV" ]]; then
    echo "SKIP mode=$MODE: no kg_comparison_result_${MODE}_dst_*.csv in $SCORES_ROOT"
    continue
  fi
  echo "Scored triples : $SCORED"
  echo "GBF result CSV : $GBF_CSV"
  if [[ -n "$LLM_CSV" ]]; then
    echo "LLM-judge CSV  : $LLM_CSV"
  else
    echo "LLM-judge CSV  : <missing — hybrid_ignorance_to_llmjudge variant will be skipped>"
  fi

  # -------------- [A] NEI split + hybrid variants --------------
  echo
  echo "=== [A] NEI split + hybrid variant CSVs (mode=$MODE) ==="
  llm_flag=""
  [[ -n "$LLM_CSV" ]] && llm_flag="--llm-judge-csv $LLM_CSV"
  python3 "$SCRIPT_DIR/nei_split_analyzer.py" \
      --scored-triples "$SCORED" \
      --gbf-csv        "$GBF_CSV" \
      $llm_flag \
      --mode           "$MODE" \
      --output-dir     "$MODE_OUT"

  # -------------- [B] Build a mode-scoped pairs.txt and run bootstrap CI --------------
  BOOT_OUT="${BASE_OUT}/bootstrap_ci_${MODE}"
  mkdir -p "$BOOT_OUT"
  PAIRS_FILE="${BOOT_OUT}/pairs.txt"

  echo
  echo "=== [B] Building pairs.txt for NEI-split bootstrap CI (mode=$MODE) ==="

  # Latest CSV for each ablation method already produced by the main
  # pipeline (relative paths from REPO_ROOT so pairs.txt is portable).
  pick_latest() {
    # $1 = folder relative to REPO_ROOT, $2 = fusion token in filename (e.g. dst, bayesian, dempster)
    local folder="$1" fusion="$2"
    local abs="$(ls -1t "${REPO_ROOT}/${folder}"/kg_comparison_result_${MODE}_${fusion}_*.csv 2>/dev/null | head -n1 || true)"
    if [[ -n "$abs" ]]; then
      python3 -c "import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))" "$abs" "$REPO_ROOT"
    fi
  }

  GBF_REL="$(pick_latest 'results/scores_averitec_v2/gpt_dst_fresh' dst)"
  BAY_REL="$(pick_latest 'results/scores_averitec_v2/gpt_bayesian' bayesian)"
  LLM_REL="$(pick_latest 'results/scores_averitec_v2/gpt_llm' llm_direct)"
  DEM_REL="$(pick_latest "results/scores_averitec_baseline/gpt_dempster_${MODE}" dempster)"
  NDS_REL="$(pick_latest "results/scores_averitec_baseline/gpt_dst_no_discount_${MODE}" dst_no_discount)"
  VNL_REL="$(pick_latest 'results/scores_averitec_baseline/vanilla_llm_no_kg' no_kg)"

  # Latest hybrid variants we just produced (in $MODE_OUT)
  # Helper to fetch latest matching CSV in $MODE_OUT and return it
  # relative to REPO_ROOT (or empty if not found).
  latest_rel() {
    python3 -c "
import os,sys,glob
p=sorted(glob.glob(os.path.join(sys.argv[1], f'kg_comparison_result_{sys.argv[2]}_{sys.argv[3]}_*.csv')))
print(os.path.relpath(p[-1], sys.argv[4]) if p else '')
" "$MODE_OUT" "$MODE" "$1" "$REPO_ROOT"
  }
  CONF_REL="$(latest_rel gbf_confident_only)"
  H_ALL_REL="$(latest_rel hybrid_all_nei_to_vanilla)"
  H_IGN_V_REL="$(latest_rel hybrid_ignorance_to_vanilla)"
  H_IGN_L_REL="$(latest_rel hybrid_ignorance_to_llmjudge)"
  LLMJ_ON_CONF_REL="$(latest_rel llmjudge_on_gbf_confident_subset)"
  VNL_ON_CONF_REL="$(latest_rel vanilla_on_gbf_confident_subset)"

  {
    echo "# Auto-generated by run_pairwise_and_sweep_NEI_only_conflicting_evidence.sh"
    echo "# Paths are RELATIVE to REPO_ROOT (portable between machines)."
    echo "# Tab-separated: label_a<TAB>file_a<TAB>label_b<TAB>file_b"
    echo
    echo "# ======= MODE: $MODE — headline: hybrid_ignorance_to_vanilla ======="
    # Emit a pair only if both sides resolved
    emit() {
      local la="$1" fa="$2" lb="$3" fb="$4"
      if [[ -n "$fa" && -n "$fb" ]]; then
        printf "%s\t%s\t%s\t%s\n" "$la" "$fa" "$lb" "$fb"
      fi
    }
    # Proposal 1b (headline) vs every baseline
    emit "Hybrid-IgnToVanilla ($MODE)" "$H_IGN_V_REL" "GBF ($MODE)"                    "$GBF_REL"
    emit "Hybrid-IgnToVanilla ($MODE)" "$H_IGN_V_REL" "LLM-as-judge ($MODE)"           "$LLM_REL"
    emit "Hybrid-IgnToVanilla ($MODE)" "$H_IGN_V_REL" "Vanilla-LLM (no KG) ($MODE)"    "$VNL_REL"
    emit "Hybrid-IgnToVanilla ($MODE)" "$H_IGN_V_REL" "Bayesian ($MODE)"               "$BAY_REL"
    emit "Hybrid-IgnToVanilla ($MODE)" "$H_IGN_V_REL" "Dempster ($MODE)"               "$DEM_REL"
    emit "Hybrid-IgnToVanilla ($MODE)" "$H_IGN_V_REL" "GBF-no-discount ($MODE)"        "$NDS_REL"

    echo
    echo "# ======= MODE: $MODE — Proposal 1a: any-NEI-to-Vanilla ======="
    emit "Hybrid-AllNeiToVanilla ($MODE)" "$H_ALL_REL" "GBF ($MODE)"                 "$GBF_REL"
    emit "Hybrid-AllNeiToVanilla ($MODE)" "$H_ALL_REL" "LLM-as-judge ($MODE)"        "$LLM_REL"
    emit "Hybrid-AllNeiToVanilla ($MODE)" "$H_ALL_REL" "Vanilla-LLM (no KG) ($MODE)" "$VNL_REL"

    echo
    echo "# ======= MODE: $MODE — alternate: ignorance-to-LLM-judge ======="
    emit "Hybrid-IgnToLLMJudge ($MODE)" "$H_IGN_L_REL" "GBF ($MODE)"          "$GBF_REL"
    emit "Hybrid-IgnToLLMJudge ($MODE)" "$H_IGN_L_REL" "LLM-as-judge ($MODE)" "$LLM_REL"
    emit "Hybrid-IgnToLLMJudge ($MODE)" "$H_IGN_L_REL" "Hybrid-IgnToVanilla ($MODE)" "$H_IGN_V_REL"

    echo
    echo "# ======= MODE: $MODE — selective accuracy on the GBF-confident subset ======="
    # These pairs answer: "on the subset where GBF was confident, do LLM-as-judge
    # and Vanilla-LLM agree with the reference verdict as often as GBF does?"
    # Both sides of each pair are pre-filtered to the same claim_ids by the
    # nei_split_analyzer, so bootstrap_ci's join-by-claim-id gives a genuine
    # apples-to-apples comparison — no need to trust bootstrap_ci to filter.
    emit "GBF-confident ($MODE)" "$CONF_REL" "LLM-as-judge-on-GBF-conf ($MODE)" "$LLMJ_ON_CONF_REL"
    emit "GBF-confident ($MODE)" "$CONF_REL" "Vanilla-LLM-on-GBF-conf ($MODE)"  "$VNL_ON_CONF_REL"
    emit "LLM-as-judge-on-GBF-conf ($MODE)" "$LLMJ_ON_CONF_REL" "Vanilla-LLM-on-GBF-conf ($MODE)" "$VNL_ON_CONF_REL"
  } > "$PAIRS_FILE"

  n_pairs=$(grep -cE '^[A-Za-z]' "$PAIRS_FILE" || true)
  echo "Wrote $n_pairs pair(s) to $PAIRS_FILE"

  if [[ "$n_pairs" -eq 0 ]]; then
    echo "SKIP bootstrap CI for mode=$MODE — no valid pairs (missing input CSVs)"
    continue
  fi

  echo
  echo "=== [B'] bootstrap_ci.py (mode=$MODE, n_resamples=$N_RESAMPLES) ==="
  python3 "$SCRIPT_DIR/bootstrap_ci.py" \
      --pairs       "$PAIRS_FILE" \
      --output-dir  "$BOOT_OUT" \
      --n-resamples "$N_RESAMPLES" \
      --seed        "$SEED"

  # -------------- [C] Optional retrieval-quality λ sweep --------------
  if [[ "$SKIP_SWEEP" != "1" ]]; then
    echo
    echo "=== [C] Retrieval-quality λ sweep (mode=$MODE, λ ∈ {$LAMBDAS}) ==="
    SWEEP_OUT="${BASE_OUT}/retrieval_quality_sweep_${MODE}"
    python3 "$SCRIPT_DIR/sweep_retrieval_quality.py" \
        --pairs       "$PAIRS_FILE" \
        --scores-file "$SCORED" \
        --output-dir  "$SWEEP_OUT" \
        --lambdas     "$LAMBDAS" \
        --n-resamples "$N_RESAMPLES" \
        --seed        "$SEED"
  fi

  any_ran=1
  echo
done

if [[ $any_ran -eq 0 ]]; then
  echo "No modes ran. Nothing to summarise." >&2
  exit 1
fi

echo
echo "All NEI-split analyses complete. Per-mode outputs:"
for MODE in $MODES_INPUT; do
  [[ -d "${BASE_OUT}/${MODE}" ]] || continue
  echo "  mode=$MODE:"
  echo "    augmented + variant CSVs → ${BASE_OUT}/${MODE}/"
  echo "    bootstrap CI              → ${BASE_OUT}/bootstrap_ci_${MODE}/"
  [[ "$SKIP_SWEEP" != "1" ]] && echo "    λ-sweep                   → ${BASE_OUT}/retrieval_quality_sweep_${MODE}/"
done
