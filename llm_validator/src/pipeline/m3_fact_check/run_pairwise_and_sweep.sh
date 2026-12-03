#!/bin/bash
# run_pairwise_and_sweep.sh
# -------------------------
# Runs the paper's headline pairwise-comparison + retrieval-quality-sweep
# stack over the CSVs produced by run_all_ablations.sh. Intended to be
# invoked AFTER run_all_ablations.sh has completed for every mode you
# want to analyse.
#
# For each retrieval mode ("docs", "gold", "answer"):
#
#   [A] Bootstrap CI:
#       run_pairwise_bootstrap_ci.py --modes <MODE>
#           → results/scores_averitec_baseline/bootstrap_ci_<mode>/
#             * pairs.txt                        (mode-scoped, relative paths)
#             * bootstrap_ci_<ts>.csv / .txt     (paper's Table 4 analog)
#
#   [B] Retrieval-quality λ sweep (AVeriTeC Table 3 analog):
#       sweep_retrieval_quality.py --pairs .../bootstrap_ci_<mode>/pairs.txt
#           → results/scores_averitec_baseline/retrieval_quality_sweep_<mode>/
#             * sweep_summary_<ts>.csv / .txt
#
# Each mode is kept in its own folder so the mode-specific
# scored_triples_<mode>.csv (used to compute q(claim)) is only ever paired
# with the CSVs from that same mode. Cross-mode contamination is precisely
# what a mixed pairs.txt + one mode's scores-file would produce (claims from
# the other modes get q=0 by default and drop out at any λ>0, silently
# corrupting the comparison).
#
# Usage:
#     # Every mode with cached scores available
#     ./run_pairwise_and_sweep.sh
#
#     # Restrict to a subset (space- or comma-separated), same syntax as
#     # run_all_ablations.sh:
#     MODES="docs gold" ./run_pairwise_and_sweep.sh
#     ./run_pairwise_and_sweep.sh --modes docs,gold
#
#     # Override the λ grid or resampling count without editing this file:
#     LAMBDAS="0.0,0.05,0.10,0.20,0.35" ./run_pairwise_and_sweep.sh
#     ./run_pairwise_and_sweep.sh --n-resamples 5000 --seed 123
#
# Environment / CLI knobs (CLI wins over env; env wins over defaults):
#     MODES        space- or comma-separated list; default "docs gold answer"
#     LAMBDAS      comma-separated λ grid; default "0.0,0.10,0.20,0.35"
#     N_RESAMPLES  bootstrap iterations; default 1000
#     SEED         RNG seed; default 42
#     SCORES_ROOT  where scored_triples_<mode>.csv live;
#                  default results/scores_averitec_v2/gpt_dst_fresh
#     BASE_OUT     parent output folder; default results/scores_averitec_baseline
#
# Prerequisites:
#     run_all_ablations.sh must have populated $SCORES_ROOT and $BASE_OUT
#     for every requested mode. Modes without a scored_triples_<mode>.csv
#     under $SCORES_ROOT are SKIPPED with a message.

set -euo pipefail

# ------------------------------------------------------------------
# Path resolution
# ------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

SCORES_ROOT="${SCORES_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
BASE_OUT="${BASE_OUT:-${REPO_ROOT}/results/scores_averitec_baseline}"

# ------------------------------------------------------------------
# Argument / env resolution
# ------------------------------------------------------------------
MODES_INPUT="${MODES:-docs gold answer}"
LAMBDAS="${LAMBDAS:-0.0,0.10,0.20,0.35}"
N_RESAMPLES="${N_RESAMPLES:-1000}"
SEED="${SEED:-42}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)        MODES_INPUT="${2:-}";  shift 2 ;;
    --lambdas)      LAMBDAS="${2:-}";       shift 2 ;;
    --n-resamples)  N_RESAMPLES="${2:-}";   shift 2 ;;
    --seed)         SEED="${2:-}";          shift 2 ;;
    --) shift; break ;;
    -h|--help)
      sed -n '2,60p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)
      echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

# Normalise commas to spaces so the loop handles both
MODES_INPUT="$(echo "$MODES_INPUT" | tr ',' ' ')"

echo "Configuration:"
echo "  REPO_ROOT   = $REPO_ROOT"
echo "  SCORES_ROOT = $SCORES_ROOT"
echo "  BASE_OUT    = $BASE_OUT"
echo "  MODES       = $MODES_INPUT"
echo "  LAMBDAS     = $LAMBDAS"
echo "  N_RESAMPLES = $N_RESAMPLES"
echo "  SEED        = $SEED"
echo

# Run from REPO_ROOT so relative paths inside pairs.txt (see
# run_pairwise_bootstrap_ci.py's --relative-paths emission and
# bootstrap_ci.read_pairs_file's REPO_ROOT-resolution) always resolve
# to the same absolute files, regardless of the caller's cwd.
cd "$REPO_ROOT"

# ------------------------------------------------------------------
# Per-mode loop
# ------------------------------------------------------------------
any_ran=0
for MODE in $MODES_INPUT; do
  SCORES_FILE="${SCORES_ROOT}/scored_triples_${MODE}.csv"
  BOOT_OUT="${BASE_OUT}/bootstrap_ci_${MODE}"
  SWEEP_OUT="${BASE_OUT}/retrieval_quality_sweep_${MODE}"

  echo "############################################################"
  echo "###  MODE: $MODE"
  echo "############################################################"

  if [[ "$MODE" != "docs" && "$MODE" != "gold" && "$MODE" != "answer" ]]; then
    echo "SKIP mode=$MODE: unknown mode (expected docs, gold, or answer)"
    continue
  fi
  if [[ ! -f "$SCORES_FILE" ]]; then
    echo "SKIP mode=$MODE: cached scores not found at $SCORES_FILE"
    echo "  Run run_all_ablations.sh --modes $MODE first to populate the cache."
    continue
  fi

  # ---------------- [A] Bootstrap CI ----------------
  echo
  echo "=== [A] Bootstrap CI (mode=$MODE) ==="
  python3 "$SCRIPT_DIR/run_pairwise_bootstrap_ci.py" \
      --modes       "$MODE" \
      --output-dir  "$BOOT_OUT" \
      --n-resamples "$N_RESAMPLES" \
      --seed        "$SEED"

  PAIRS_FILE="${BOOT_OUT}/pairs.txt"
  if [[ ! -f "$PAIRS_FILE" ]]; then
    echo "  ERROR: expected $PAIRS_FILE not produced — skipping sweep for mode=$MODE"
    continue
  fi

  # ---------------- [B] Retrieval-quality λ sweep ----------------
  echo
  echo "=== [B] Retrieval-quality λ sweep (mode=$MODE, λ ∈ {$LAMBDAS}) ==="
  python3 "$SCRIPT_DIR/sweep_retrieval_quality.py" \
      --pairs       "$PAIRS_FILE" \
      --scores-file "$SCORES_FILE" \
      --output-dir  "$SWEEP_OUT" \
      --lambdas     "$LAMBDAS" \
      --n-resamples "$N_RESAMPLES" \
      --seed        "$SEED"

  any_ran=1
  echo
done

if [[ $any_ran -eq 0 ]]; then
  echo "No modes ran. Nothing to summarise." >&2
  exit 1
fi

echo
echo "All done. Per-mode outputs:"
for MODE in $MODES_INPUT; do
  if [[ -d "${BASE_OUT}/bootstrap_ci_${MODE}" ]]; then
    echo "  mode=$MODE:"
    echo "    bootstrap CI  → ${BASE_OUT}/bootstrap_ci_${MODE}/"
    echo "    λ-sweep       → ${BASE_OUT}/retrieval_quality_sweep_${MODE}/"
  fi
done
