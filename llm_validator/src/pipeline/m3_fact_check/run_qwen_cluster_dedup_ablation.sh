#!/bin/bash
# run_qwen_cluster_dedup_ablation.sh
# ---------------------------------
# Cluster-dedup DST refusion using the pipeline's Qwen embedding
# (same VectorSim used by kg_comparison_verifier.verify_claim_dst's
# Shafer discount step). No LLM calls; reuses cached (E, W) scores
# from scored_triples_<mode>.csv and the Qwen embedding cache
# text_embeddings_cache.pt.
#
# For each mode (docs, gold, answer):
#   [A] Qwen-cluster-dedup L2+Yager refusion
#         → results/scores_averitec_baseline_qwen_cluster_dedup/<mode>/
#   [B] Build Hybrid variant (verdict where confident, else Vanilla-LLM)
#   [C] Bootstrap CI + λ sweep vs:
#         - L2-Yager (no dedup)
#         - L2-Yager-Hybrid (from earlier)
#         - Vanilla-LLM
#         - LLM-as-judge
#         - GBF-as-is
#         - char-trigram-CD (previous experiment) — sanity check that
#           the Qwen version compresses more and differs from lexical.
#
# Prerequisites (must be installed on the machine that runs this):
#   - sentence-transformers, torch (VectorSim's dependencies)
#   - The pipeline's text_embeddings_cache.pt (auto-loaded by VectorSim)
#
# Usage:
#     ./run_qwen_cluster_dedup_ablation.sh
#     ./run_qwen_cluster_dedup_ablation.sh --modes docs --tau-sim 0.72
#     QWEN_MODEL="Qwen/Qwen3-Embedding-4B" ./run_qwen_cluster_dedup_ablation.sh
#
# Knobs:
#     MODES        default "docs gold answer"
#     TAU_SIM      cosine sim threshold; default 0.72
#     QWEN_MODEL   default "Qwen/Qwen3-Embedding-0.6B"
#     N_RESAMPLES  bootstrap iterations; default 1000
#     LAMBDAS      λ grid; default "0.0,0.10,0.20,0.35,0.45"
#     SCORES_ROOT  results/scores_averitec_v2/gpt_dst_fresh
#     LLM_JUDGE_ROOT  results/scores_averitec_v2/gpt_llm
#     BASE_OUT     results/scores_averitec_baseline_qwen_cluster_dedup

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

SCORES_ROOT="${SCORES_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_dst_fresh}"
LLM_JUDGE_ROOT="${LLM_JUDGE_ROOT:-${REPO_ROOT}/results/scores_averitec_v2/gpt_llm}"
BASE_OUT="${BASE_OUT:-${REPO_ROOT}/results/scores_averitec_baseline_qwen_cluster_dedup}"

MODES_INPUT="${MODES:-docs gold answer}"
TAU_SIM="${TAU_SIM:-0.72}"
QWEN_MODEL="${QWEN_MODEL:-Qwen/Qwen3-Embedding-0.6B}"
N_RESAMPLES="${N_RESAMPLES:-1000}"
LAMBDAS="${LAMBDAS:-0.0,0.10,0.20,0.35,0.45}"
NEI='INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE'

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)       MODES_INPUT="${2:-}"; shift 2 ;;
    --tau-sim)     TAU_SIM="${2:-}";     shift 2 ;;
    --qwen-model)  QWEN_MODEL="${2:-}";  shift 2 ;;
    --n-resamples) N_RESAMPLES="${2:-}"; shift 2 ;;
    --lambdas)     LAMBDAS="${2:-}";     shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,32p' "${BASH_SOURCE[0]}"; exit 0 ;;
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
echo "  TAU_SIM        = $TAU_SIM"
echo "  QWEN_MODEL     = $QWEN_MODEL"
echo "  N_RESAMPLES    = $N_RESAMPLES"
echo "  LAMBDAS        = $LAMBDAS"
echo

cd "$REPO_ROOT"
mkdir -p "$BASE_OUT"
relpath() { python3 -c "import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))" "$1" "$REPO_ROOT"; }

for MODE in $MODES_INPUT; do
  case "$MODE" in docs|gold|answer) ;; *) echo "SKIP $MODE"; continue ;; esac
  SCORED="${SCORES_ROOT}/scored_triples_${MODE}.csv"
  GBF_ABS="$(ls -1t "${SCORES_ROOT}"/kg_comparison_result_${MODE}_dst_*.csv 2>/dev/null | head -n1 || true)"
  LLM_ABS="$(ls -1t "${LLM_JUDGE_ROOT}"/kg_comparison_result_${MODE}_llm_direct_*.csv 2>/dev/null | head -n1 || true)"
  MODE_OUT="${BASE_OUT}/${MODE}"

  echo "############################################################"
  echo "###  MODE: $MODE"
  echo "############################################################"
  [[ -f "$SCORED"  ]] || { echo "SKIP $MODE: missing $SCORED"; continue; }
  [[ -n "$GBF_ABS" ]] || { echo "SKIP $MODE: no GBF result CSV"; continue; }

  # ---------- [A] Qwen-based cluster-dedup refusion ----------
  echo
  echo "=== [A] Qwen-cluster-dedup L2+Yager refusion (mode=$MODE, tau=$TAU_SIM, model=$QWEN_MODEL) ==="
  python3 "$SCRIPT_DIR/qwen_cluster_dedup_refusion.py" \
      --scored-triples "$SCORED" \
      --gbf-csv        "$GBF_ABS" \
      --mode           "$MODE" \
      --output-dir     "$MODE_OUT" \
      --tau-sim        "$TAU_SIM" \
      --qwen-model     "$QWEN_MODEL"

  QCD_ABS="$(ls -1t "$MODE_OUT"/kg_comparison_result_${MODE}_l2yager_qwen_cluster_dedup_*.csv | head -n1)"

  # ---------- [B] Hybrid variant (Qwen-CD + Vanilla-LLM fallback on NEI) ----------
  echo
  echo "=== [B] Building Qwen-CD-Hybrid (Vanilla-LLM fallback on NEI) ==="
  QCDHYB_ABS="$(python3 << PYINNER
import csv, os
from datetime import datetime
NEI = '${NEI}'
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
inp = '${QCD_ABS}'; out_dir = '${MODE_OUT}'
rows = list(csv.DictReader(open(inp)))
n_swap = 0
for r in rows:
    if r.get('with_kg_verdict') == NEI:
        vlm = r.get('without_kg_verdict','') or NEI
        ans = r.get('answer_verdict','') or ''
        human = r.get('human_verdict','') or ''
        r['with_kg_verdict'] = vlm
        r['with_kg_vs_answer_is_correct'] = str(vlm==ans and ans!='').lower() if ans else ''
        r['with_kg_vs_human_is_correct'] = str(vlm==human and human!='').lower() if human else ''
        r['with_kg_direct_match'] = str((vlm or '').strip().upper()==(ans or '').strip().upper()).lower() if ans else ''
        r['with_kg_llm_accuracy'] = ''
        r['with_kg_llm_agrees_with_direct'] = ''
        r['with_kg_explanation'] = '[qwen-cluster-dedup-Hybrid]'
        n_swap += 1
out = os.path.join(out_dir, f'kg_comparison_result_${MODE}_l2yager_qcd_hybrid_{ts}.csv')
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction='ignore')
    w.writeheader(); w.writerows(rows)
print(out)
import sys; print(f'  {n_swap}/{len(rows)} NEI swapped to Vanilla-LLM', file=sys.stderr)
PYINNER
)"
  echo "  wrote $QCDHYB_ABS"

  # ---------- [C] Bootstrap CI + λ sweep vs everything ----------
  BOOT_OUT="${BASE_OUT}/bootstrap_ci_${MODE}"
  SWEEP_OUT="${BASE_OUT}/retrieval_quality_sweep_${MODE}"
  mkdir -p "$BOOT_OUT" "$SWEEP_OUT"
  PAIRS_FILE="${BOOT_OUT}/pairs.txt"

  # Comparators — from earlier ablations
  L2Y_ABS="$(ls -1t "${REPO_ROOT}"/results/scores_averitec_baseline_L2_softmax/${MODE}/kg_comparison_result_${MODE}_l2_yager_refused_*.csv 2>/dev/null | head -n1 || true)"
  L2YHYB_ABS="$(ls -1t "${REPO_ROOT}"/results/scores_averitec_baseline_L2_hybrid_lambda_sweep/${MODE}/kg_comparison_result_${MODE}_l2_yager_hybrid_*.csv 2>/dev/null | head -n1 || true)"
  VLM_ABS="$(ls -1t "${REPO_ROOT}"/results/scores_averitec_baseline/vanilla_llm_no_kg/kg_comparison_result_${MODE}_no_kg_*.csv 2>/dev/null | head -n1 || true)"
  CTCD_ABS="$(ls -1t "${REPO_ROOT}"/results/scores_averitec_baseline_cluster_dedup/${MODE}/kg_comparison_result_${MODE}_l2yager_cluster_dedup_*.csv 2>/dev/null | head -n1 || true)"

  {
    echo "# Auto-generated by run_qwen_cluster_dedup_ablation.sh"
    echo "# Paths RELATIVE to REPO_ROOT. Tab-separated."
    echo
    emit() { local la="$1" fa="$2" lb="$3" fb="$4"; [[ -n "$fa" && -n "$fb" ]] && printf "%s\t%s\t%s\t%s\n" "$la" "$(relpath "$fa")" "$lb" "$(relpath "$fb")"; }
    echo "# Qwen-CD vs previous variants (no-dedup, char-trigram-CD, GBF-as-is)"
    emit "Qwen-CD ($MODE)"           "$QCD_ABS"    "L2-Yager (no dedup) ($MODE)"       "$L2Y_ABS"
    emit "Qwen-CD ($MODE)"           "$QCD_ABS"    "char-trigram-CD ($MODE)"           "$CTCD_ABS"
    emit "Qwen-CD ($MODE)"           "$QCD_ABS"    "GBF-as-is ($MODE)"                 "$GBF_ABS"
    echo
    echo "# Qwen-CD-Hybrid vs baselines and prior Hybrid"
    emit "Qwen-CD-Hybrid ($MODE)"    "$QCDHYB_ABS" "L2-Yager-Hybrid ($MODE)"           "$L2YHYB_ABS"
    emit "Qwen-CD-Hybrid ($MODE)"    "$QCDHYB_ABS" "Vanilla-LLM (no KG) ($MODE)"       "$VLM_ABS"
    emit "Qwen-CD-Hybrid ($MODE)"    "$QCDHYB_ABS" "LLM-as-judge ($MODE)"              "$LLM_ABS"
  } > "$PAIRS_FILE"
  n_pairs=$(grep -cE '^[A-Za-z]' "$PAIRS_FILE" || true)
  echo "Wrote $n_pairs pair(s) to $PAIRS_FILE"

  if [[ "$n_pairs" -gt 0 ]]; then
    echo
    echo "=== [D] bootstrap_ci (mode=$MODE, n=$N_RESAMPLES) ==="
    python3 "$SCRIPT_DIR/bootstrap_ci.py" \
        --pairs "$PAIRS_FILE" --output-dir "$BOOT_OUT" \
        --n-resamples "$N_RESAMPLES" --seed 42

    echo
    echo "=== [E] Retrieval-quality λ sweep (mode=$MODE) ==="
    python3 "$SCRIPT_DIR/sweep_retrieval_quality.py" \
        --pairs "$PAIRS_FILE" --scores-file "$SCORED" --output-dir "$SWEEP_OUT" \
        --lambdas "$LAMBDAS" --n-resamples "$N_RESAMPLES"
  fi
  echo
done

echo "Done. Outputs under: $BASE_OUT"
