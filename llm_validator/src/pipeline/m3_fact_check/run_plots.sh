#!/bin/bash
# run_plots.sh
# ------------
# Generates every paper-facing figure that depends on the ablation +
# sweep outputs. Intended to be invoked AFTER run_pairwise_and_sweep.sh
# has produced the per-mode sweep_summary_*.csv files.
#
# For each retrieval mode ("docs", "gold", "answer") we look for
#     $BASE_OUT/retrieval_quality_sweep_<mode>/sweep_summary_<ts>.csv
# (picking the LATEST timestamp automatically), then invoke
# plot_accuracy_vs_lambda.py to write the paper's Table-3-analog figures:
#     * accuracy_vs_lambda_<reference>_<ts>.png
#     * macroF1_vs_lambda_<reference>_<ts>.png
# in the same folder alongside the sweep CSV. `<reference>` is either
# "answer" (LLM-judged ground truth) or "human" (human_eval.csv), one
# figure per reference the sweep CSV contains.
#
# The joint "KG-helps" scatter (baseline_comparison_kg_helps_*.png) is
# NOT re-emitted here because compare_fusion_baselines.py is already the
# final step of run_all_ablations.sh — re-running it would just overwrite
# the identical figure.
#
# Usage:
#     ./run_plots.sh
#     ./run_plots.sh --modes docs,gold
#     MODES="answer" ./run_plots.sh
#
# Env / CLI knobs (CLI wins over env; env wins over defaults):
#     MODES        space- or comma-separated list; default "docs gold answer"
#     BASE_OUT     parent output folder; default results/scores_averitec_baseline
#
# Modes without a retrieval_quality_sweep_<mode>/ folder — or with the
# folder but no sweep_summary_*.csv — are SKIPPED with a message pointing
# you at run_pairwise_and_sweep.sh to produce them.

set -euo pipefail

# ------------------------------------------------------------------
# Path resolution
# ------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

BASE_OUT="${BASE_OUT:-${REPO_ROOT}/results/scores_averitec_baseline}"

# ------------------------------------------------------------------
# Argument / env resolution
# ------------------------------------------------------------------
MODES_INPUT="${MODES:-docs gold answer}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes) MODES_INPUT="${2:-}"; shift 2 ;;
    --) shift; break ;;
    -h|--help)
      sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)
      echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

MODES_INPUT="$(echo "$MODES_INPUT" | tr ',' ' ')"

echo "Configuration:"
echo "  REPO_ROOT = $REPO_ROOT"
echo "  BASE_OUT  = $BASE_OUT"
echo "  MODES     = $MODES_INPUT"
echo

cd "$REPO_ROOT"

# ------------------------------------------------------------------
# Per-mode loop — locate latest sweep CSV, invoke the plotter
# ------------------------------------------------------------------
any_ran=0
for MODE in $MODES_INPUT; do
  SWEEP_DIR="${BASE_OUT}/retrieval_quality_sweep_${MODE}"

  echo "############################################################"
  echo "###  MODE: $MODE"
  echo "############################################################"

  if [[ ! -d "$SWEEP_DIR" ]]; then
    echo "SKIP mode=$MODE: no sweep directory at $SWEEP_DIR"
    echo "  Run: ./src/pipeline/m3_fact_check/run_pairwise_and_sweep.sh --modes $MODE"
    continue
  fi

  # Latest sweep_summary_*.csv (embedded timestamp lexicographically sorts
  # correctly, so `ls -t` on mtime and lexicographic order agree in practice).
  SWEEP_CSV=$(ls -1t "$SWEEP_DIR"/sweep_summary_*.csv 2>/dev/null | head -n1 || true)
  if [[ -z "$SWEEP_CSV" ]]; then
    echo "SKIP mode=$MODE: no sweep_summary_*.csv in $SWEEP_DIR"
    echo "  Run: ./src/pipeline/m3_fact_check/run_pairwise_and_sweep.sh --modes $MODE"
    continue
  fi

  echo "Sweep CSV: $SWEEP_CSV"
  echo
  echo "=== plot_accuracy_vs_lambda.py (mode=$MODE) ==="
  python3 "$SCRIPT_DIR/plot_accuracy_vs_lambda.py" \
      --sweep-csv  "$SWEEP_CSV" \
      --output-dir "$SWEEP_DIR"

  any_ran=1
  echo
done

if [[ $any_ran -eq 0 ]]; then
  echo "No modes had a sweep CSV to plot. Nothing produced." >&2
  exit 1
fi

echo
echo "All plots written. Per-mode outputs:"
for MODE in $MODES_INPUT; do
  SWEEP_DIR="${BASE_OUT}/retrieval_quality_sweep_${MODE}"
  if [[ -d "$SWEEP_DIR" ]]; then
    PNGS=$(ls -1 "$SWEEP_DIR"/*.png 2>/dev/null | wc -l | tr -d ' ')
    if [[ "$PNGS" != "0" ]]; then
      echo "  mode=$MODE ($PNGS png(s)) → $SWEEP_DIR/"
    fi
  fi
done
