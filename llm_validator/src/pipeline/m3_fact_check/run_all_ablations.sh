#!/bin/bash
# run_all_ablations.sh
# --------------------
# Runs every fusion method needed to populate the paper's pairwise
# comparison table, for each retrieval mode ("docs", "gold", "answer"):
#
#   Headline method (produces the cached (E_i, W_i) scores everything else reuses):
#       [1] GBF (DST + Yager + Shafer discounting)    →  ${SCORES_ROOT}/
#           If scored_triples_<mode>.csv already exists, this re-fuses it
#           without any LLM calls. Otherwise it scores triples from scratch
#           (LLM per triple) and writes the cache alongside the result CSV.
#
#   Ablations (re-fuse cached (E_i, W_i) scores; no LLM calls):
#       [2] Dempster's rule                           →  gpt_dempster_<mode>/
#       [3] DST + Yager without Shafer discounting    →  gpt_dst_no_discount_<mode>/
#       [4] Bayesian fusion (previous-paper method)   →  results/.../gpt_bayesian/
#
#   Baselines that use the LLM:
#       [5] LLM-as-judge (--fusion llm_direct)        →  results/.../gpt_llm/
#           Calls the LLM ONCE per claim per mode. Under --topics 0-19 that's
#           20 calls per mode, up to 60 across all three.
#
#   Sensitivity study (no LLM calls):
#       [6] Bayesian threshold sensitivity sweep      →  bayesian_threshold_sensitivity_<mode>/
#
#   Synthetic baseline (no LLM calls, uses cached without_kg verdicts):
#       [7] Vanilla-LLM (no KG)                       →  vanilla_llm_no_kg/
#
# Per-mode inputs:
#     mode      config file (per-mode override via env var)         cached scores
#     ------    -------------------------------------------------   -----------------------
#     docs      $CONFIG_DOCS   (default: kg_comparison_config.yaml)         scored_triples_docs.csv
#     gold      $CONFIG_GOLD   (default: kg_comparison_config_gold.yaml)    scored_triples_gold.csv
#     answer    $CONFIG_ANSWER (default: kg_comparison_config_answer.yaml)  scored_triples_answer.csv
#
# All three cached-scores files live under
#     ${SCORES_ROOT:-results/scores_averitec_v2/gpt_dst_fresh}/
# GBF (step [1]) fills them in on first run and re-fuses on subsequent runs;
# the ablations (steps [2]-[4]) always re-fuse without LLM calls.
#
# Usage:
#   # All available modes
#   ./run_all_ablations.sh
#
#   # Restrict to a subset (space- OR comma-separated):
#   MODES="docs gold" ./run_all_ablations.sh
#   ./run_all_ablations.sh --modes docs,gold
#
#   # Override the per-mode config file (paths relative to cwd or absolute):
#   CONFIG_DOCS=my_docs_config.yaml ./run_all_ablations.sh
#
#   # Smoke-test on a claim subset (overrides config's `topics` field via
#   # the newly-added --topics CLI on kg_comparison_verifier and
#   # ablation_kg_verifier). Range or comma-list, same syntax as the config.
#   TOPICS="0-19"       ./run_all_ablations.sh
#   TOPICS="0,1,5,10"   ./run_all_ablations.sh --modes docs
#   ./run_all_ablations.sh --topics 0-19
#
# After all reruns finish, generate the joint comparison report:
#   python3 compare_fusion_baselines.py --parent-dir results/scores_averitec_baseline

set -euo pipefail

# ------------------------------------------------------------------
# Path resolution
# ------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

SCORES_ROOT="${SCORES_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
BASE_OUT="${REPO_ROOT}/results/scores_averitec_baseline"

# ------------------------------------------------------------------
# LLM-verdict caches (shared across every ablation and every mode)
# ------------------------------------------------------------------
# verify_without_kg is one LLM call per claim and mode-independent, so a single
# cache is safe to reuse across every fusion method + every mode. The old
# behaviour re-ran that LLM call for every (mode, fusion) pair — a full
# smoke-test on --topics 0-19 with 3 modes × 5 methods was 300 duplicated
# calls. With this cache: 20 calls total.
#
# verify_with_kg_direct (LLM-as-judge) is one call per claim but mode-DEPENDENT
# (the LLM sees the raw triples), so we use a separate cache file per mode.
# Even so, that call fires once per mode instead of once per (mode, run).
CACHE_DIR="${BASE_OUT}/llm_caches"
WITHOUT_KG_CACHE="${CACHE_DIR}/without_kg_verdicts.json"
mkdir -p "$CACHE_DIR"

with_kg_cache_for_mode() {
  echo "${CACHE_DIR}/with_kg_llm_direct_verdicts_${1}.json"
}

# ------------------------------------------------------------------
# Mode selection
# ------------------------------------------------------------------
# Positional --modes takes precedence over env; env $MODES takes precedence
# over the default. Accepts space- or comma-separated lists.
MODES_INPUT="${MODES:-docs gold answer}"
TOPICS_INPUT="${TOPICS:-}"
# Simple pre-loop arg parser so callers can pass either --modes or --topics
# in any order and mix them with env vars. Repeats are OK; last one wins.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)  MODES_INPUT="${2:-}"; shift 2 ;;
    --topics) TOPICS_INPUT="${2:-}"; shift 2 ;;
    *) break ;;
  esac
done
# Normalise commas to spaces for the loop
MODES_INPUT="$(echo "$MODES_INPUT" | tr ',' ' ')"

# Build the argv fragment appended to every verifier invocation below. Empty
# when TOPICS_INPUT is unset, so callers who never touch --topics see zero
# difference from the previous behaviour.
TOPICS_ARGS=()
if [[ -n "$TOPICS_INPUT" ]]; then
  TOPICS_ARGS=(--topics "$TOPICS_INPUT")
fi

# ------------------------------------------------------------------
# Per-mode configuration
# ------------------------------------------------------------------
# Config-file path per mode. Each can be overridden via env var; the
# defaults match the config files already in this folder.
CONFIG_DOCS="${CONFIG_DOCS:-$SCRIPT_DIR/kg_comparison_config.yaml}"
CONFIG_GOLD="${CONFIG_GOLD:-$SCRIPT_DIR/kg_comparison_config_gold.yaml}"
CONFIG_ANSWER="${CONFIG_ANSWER:-$SCRIPT_DIR/kg_comparison_config_answer.yaml}"

config_for_mode() {
  case "$1" in
    docs)   echo "$CONFIG_DOCS" ;;
    gold)   echo "$CONFIG_GOLD" ;;
    answer) echo "$CONFIG_ANSWER" ;;
    *)      echo "" ;;
  esac
}

scores_file_for_mode() {
  echo "${SCORES_ROOT}/scored_triples_${1}.csv"
}

# ------------------------------------------------------------------
# Step 0: canonical answer_verdicts.json (one-time, mode-independent)
# ------------------------------------------------------------------
# Reference verdicts are extracted from expected_answer_<id>.txt files by an
# LLM call, so per-run drift can produce different labels for the same claim
# and desync accuracy computations across ablation runs. We extract the
# canonical verdicts ONCE and cache to answer_verdicts.json; every ablation
# CSV produced below is then backfilled against that cache in step 4.
#
# `expected_answer_<id>.txt` is dataset-wide, not mode-specific — every mode
# points to the same claims and answers folder — so one extraction pass is
# enough. We use whichever of the three configs was resolved first.
ANSWER_VERDICTS_JSON="${BASE_OUT}/answer_verdicts.json"
FIRST_AVAILABLE_CONFIG=""
for m in $MODES_INPUT; do
  c="$(config_for_mode "$m")"
  if [[ -n "$c" && -f "$c" ]]; then
    FIRST_AVAILABLE_CONFIG="$c"
    break
  fi
done
if [[ -z "$FIRST_AVAILABLE_CONFIG" ]]; then
  echo "ERROR: no config file resolved for modes: $MODES_INPUT" >&2
  exit 1
fi

mkdir -p "$BASE_OUT"

if [[ -n "$TOPICS_INPUT" ]]; then
  echo "Restricting to topics: $TOPICS_INPUT   (overrides each config's 'topics' field)"
fi

echo "=== [0/9] Canonical answer_verdicts.json (mode-independent) ==="
if [[ -s "$ANSWER_VERDICTS_JSON" ]]; then
  echo "Reusing existing $ANSWER_VERDICTS_JSON"
else
  echo "Extracting via $FIRST_AVAILABLE_CONFIG"
  cd "$REPO_ROOT"
  python3 "$SCRIPT_DIR/extract_answer_verdicts.py" \
      --config "$FIRST_AVAILABLE_CONFIG" \
      --output "$ANSWER_VERDICTS_JSON" \
      ${TOPICS_ARGS[@]+"${TOPICS_ARGS[@]}"}
fi

# ------------------------------------------------------------------
# Step 1–6: per-mode GBF headline + ablation fusions + threshold sensitivity
# ------------------------------------------------------------------
# For each mode we produce these artefacts, tagged with the mode name in the
# output folder so the joint comparison in step [9] can group them:
#
#     ${SCORES_ROOT}/                              (GBF headline; also holds
#                                                   scored_triples_<mode>.csv)
#     $BASE_OUT/gpt_dempster_<mode>/
#     $BASE_OUT/gpt_dst_no_discount_<mode>/
#     $BAYESIAN_OUT
#     $LLM_JUDGE_OUT
#     $BASE_OUT/bayesian_threshold_sensitivity_<mode>/
#     $BASE_OUT/vanilla_llm_no_kg/
#
# GBF (step [1]) is the SINGLE step that actually scores triples. If the
# per-mode scored_triples cache already exists it re-fuses it (no LLM);
# otherwise it scores from scratch (LLM per triple) and writes the cache
# in place. Every downstream step then --use-stored-scores over that cache.
for MODE in $MODES_INPUT; do
  CONFIG="$(config_for_mode "$MODE")"
  SCORES_FILE="$(scores_file_for_mode "$MODE")"

  echo
  echo "############################################################"
  echo "###  MODE: $MODE"
  echo "############################################################"

  if [[ -z "$CONFIG" ]]; then
    echo "SKIP mode=$MODE: no config resolved (valid modes: docs, gold, answer)"
    continue
  fi
  if [[ ! -f "$CONFIG" ]]; then
    echo "SKIP mode=$MODE: config not found at $CONFIG"
    continue
  fi
  echo "Config:      $CONFIG"
  echo "Scores file: $SCORES_FILE"
  if [[ -f "$SCORES_FILE" ]]; then
    echo "  (cache exists — GBF will re-fuse it without LLM triple-scoring calls)"
  else
    echo "  (cache MISSING — GBF will score triples from scratch and create it)"
  fi

  # Absolute-path the config so cd $REPO_ROOT below doesn't break relative resolutions.
  CONFIG_ABS="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"

  # Run from REPO_ROOT, not SCRIPT_DIR: $CONFIG's own contents (source_triples_dir,
  # human_eval_file, matched_triples_dir, ...) are relative paths written assuming
  # cwd == REPO_ROOT, matching how this pipeline is normally invoked directly.
  cd "$REPO_ROOT"

  # Outputs are split by folder so run_pairwise_bootstrap_ci.py auto-discovers
  # each baseline's CSV in the right place, regardless of which timestamp is
  # latest. Bayesian and LLM-as-judge fusion runs land under
  # scores_averitec_v2/{gpt_bayesian, gpt_llm}/ to match the historical folder
  # names (still discoverable via find_latest_result_csv, which filters by
  # the mode token inside the filename).
  BAYESIAN_OUT="${REPO_ROOT}/results/scores_averitec_v2/gpt_bayesian"
  LLM_JUDGE_OUT="${REPO_ROOT}/results/scores_averitec_v2/gpt_llm"
  VANILLA_LLM_OUT="${BASE_OUT}/vanilla_llm_no_kg"

  # Per-mode with-KG-direct cache (see comment near CACHE_DIR above).
  WITH_KG_CACHE="$(with_kg_cache_for_mode "$MODE")"

  # Common cache flags appended to every verifier invocation. Non-llm_direct
  # fusions ignore --with-kg-cache; passing it unconditionally is safe and
  # keeps the shell simpler.
  CACHE_ARGS=(--without-kg-cache "$WITHOUT_KG_CACHE" --with-kg-cache "$WITH_KG_CACHE")

  # GBF (DST + Yager + Shafer discounting) — the headline method. Writes to
  # $SCORES_ROOT (the "gpt_dst_fresh" folder run_pairwise_bootstrap_ci.py
  # discovers automatically). Also produces scored_triples_<mode>.csv,
  # which every subsequent step re-fuses via --use-stored-scores. If the
  # cache exists, GBF re-fuses it without any LLM triple-scoring calls;
  # otherwise it scores from scratch. Either way this step is the single
  # source of the cached (E_i, W_i) scores for the whole ablation table.
  GBF_STORED_ARGS=()
  if [[ -f "$SCORES_FILE" ]]; then
    GBF_STORED_ARGS=(--use-stored-scores --scores-file "$SCORES_FILE")
  fi
  echo
  echo "=== [1/9] GBF (DST + Yager + Shafer discounting, mode=$MODE) ==="
  python3 "$SCRIPT_DIR/kg_comparison_verifier.py" \
      --config "$CONFIG_ABS" \
      --mode "$MODE" \
      --fusion dst \
      --output-dir "$SCORES_ROOT" \
      ${GBF_STORED_ARGS[@]+"${GBF_STORED_ARGS[@]}"} \
      ${TOPICS_ARGS[@]+"${TOPICS_ARGS[@]}"} \
      ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"}

  # After GBF, scored_triples_<mode>.csv is guaranteed to exist under
  # $SCORES_ROOT (either it was already there and we re-fused it, or GBF
  # just wrote it). Every ablation below uses it via --use-stored-scores.
  if [[ ! -f "$SCORES_FILE" ]]; then
    echo "ERROR: GBF completed but $SCORES_FILE still missing — cannot continue mode=$MODE"
    continue
  fi

  echo
  echo "=== [2/9] Dempster's rule (mode=$MODE) ==="
  python3 "$SCRIPT_DIR/ablation_kg_verifier.py" \
      --config "$CONFIG_ABS" \
      --mode "$MODE" \
      --fusion dempster \
      --use-stored-scores \
      --scores-file "$SCORES_FILE" \
      --output-dir "$BASE_OUT/gpt_dempster_${MODE}" \
      ${TOPICS_ARGS[@]+"${TOPICS_ARGS[@]}"} \
      ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"}

  echo
  echo "=== [3/9] DST without Shafer discounting (mode=$MODE) ==="
  python3 "$SCRIPT_DIR/ablation_kg_verifier.py" \
      --config "$CONFIG_ABS" \
      --mode "$MODE" \
      --fusion dst_no_discount \
      --use-stored-scores \
      --scores-file "$SCORES_FILE" \
      --output-dir "$BASE_OUT/gpt_dst_no_discount_${MODE}" \
      ${TOPICS_ARGS[@]+"${TOPICS_ARGS[@]}"} \
      ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"}

  # Bayesian fusion baseline — the previous paper's method, re-fused over the
  # SAME cached scores as GBF/Dempster/no-discount, so accuracy differences
  # isolate the fusion mechanism from the retrieval and per-triple-scoring
  # steps. No LLM triple scoring.
  echo
  echo "=== [4/9] Bayesian fusion (mode=$MODE) ==="
  python3 "$SCRIPT_DIR/kg_comparison_verifier.py" \
      --config "$CONFIG_ABS" \
      --mode "$MODE" \
      --fusion bayesian \
      --use-stored-scores \
      --scores-file "$SCORES_FILE" \
      --output-dir "$BAYESIAN_OUT" \
      ${TOPICS_ARGS[@]+"${TOPICS_ARGS[@]}"} \
      ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"}

  # LLM-as-judge baseline — the LLM gets the same top-k triples and is asked
  # for ONE direct verdict. Cannot use --use-stored-scores (the per-triple
  # E/W scores are irrelevant for this fusion), so this call DOES hit the
  # LLM once per claim. Under --topics 0-19 that's 20 calls per mode — and
  # thanks to $WITH_KG_CACHE, only the FIRST run for each (mode, claim)
  # pays that price; subsequent reruns short-circuit to the cached verdict.
  echo
  echo "=== [5/9] LLM-as-judge (mode=$MODE) ==="
  python3 "$SCRIPT_DIR/kg_comparison_verifier.py" \
      --config "$CONFIG_ABS" \
      --mode "$MODE" \
      --fusion llm_direct \
      --output-dir "$LLM_JUDGE_OUT" \
      ${TOPICS_ARGS[@]+"${TOPICS_ARGS[@]}"} \
      ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"}

  echo
  echo "=== [6/9] Bayesian threshold sensitivity sweep (mode=$MODE) ==="
  python3 "$SCRIPT_DIR/bayesian_threshold_sensitivity.py" \
      --scores-file "$SCORES_FILE" \
      --human-eval-file "$SCRIPT_DIR/human_eval.csv" \
      --output-dir "$BASE_OUT/bayesian_threshold_sensitivity_${MODE}"

  # Vanilla-LLM (no KG) synthetic baseline. The pipeline already computed
  # `without_kg_verdict` per claim during the GBF fusion pass; the converter
  # just swaps it into the `with_kg_verdict` position so the CSV behaves like
  # a first-class "method run" for bootstrap_ci and sweep_retrieval_quality.
  # We take the source CSV from the GBF gpt_dst_fresh folder — the latest
  # kg_comparison_result_${MODE}_dst_*.csv on disk.
  echo
  echo "=== [7/9] Vanilla-LLM (no KG) baseline (mode=$MODE) ==="
  GBF_SRC_CSV=$(ls -t "$SCORES_ROOT"/kg_comparison_result_${MODE}_dst_*.csv 2>/dev/null | head -1)
  if [[ -n "$GBF_SRC_CSV" ]]; then
    python3 "$SCRIPT_DIR/make_no_kg_baseline_csv.py" \
        --source "$GBF_SRC_CSV" \
        --output-dir "$VANILLA_LLM_OUT"
  else
    echo "  SKIP (no GBF result CSV found in $SCORES_ROOT for mode=$MODE)"
  fi
done

# ------------------------------------------------------------------
# Step 4: backfill canonical answer_verdict into every ablation CSV
# ------------------------------------------------------------------
# Every kg_comparison_result_*.csv written above went through get_answer_verdict
# again during that run; rewrite them so the reference verdict matches the
# cache from step 0. Without this, ablation accuracies aren't comparable
# across method-pairs (or across modes) even at fixed fusion_method.
echo
echo "=== [8/9] Backfill answer_verdicts into every ablation CSV ==="
python3 "$SCRIPT_DIR/backfill_answer_verdicts.py" \
    --verdicts "$ANSWER_VERDICTS_JSON" \
    --results-dir "$BASE_OUT"

# ------------------------------------------------------------------
# Step 5: joint comparison + charts across every subfolder produced above
# ------------------------------------------------------------------
echo
echo "=== [9/9] Joint comparison report ==="
cd "$REPO_ROOT"
python3 src/pipeline/m3_fact_check/compare_fusion_baselines.py \
    --parent-dir "$BASE_OUT"

echo
echo "All ablations complete. Results under: $BASE_OUT"
