#!/usr/bin/env python3
"""
flat_dst_4axis.py
-----------------
Compute a refined per-triple (E, W) from the 4-axis features
(direction, directness, relevance, numeric_temporal) and run the same
L2 BBA + Yager fusion as the original Flat DST pipeline. No new LLM
calls — inputs are the already-computed columns from
`scored_triples_{mode}_4axis.csv` produced by `four_axis_triple_scorer.py`.

Outputs two files:
  1. scored_triples_{mode}_4axis_refined.csv — a drop-in replacement for
     scored_triples_{mode}.csv but with the refined (E, W). Downstream
     tools (qwen_cluster_dedup_refusion.py, hyperparam_sweep_dst.py,
     bootstrap_ci.py) can consume it unchanged.
  2. kg_comparison_result_{mode}_flatDST4axis_{ts}.csv — direct Flat DST
     verdicts (Yager over L2 BBAs on the refined (E, W)) in the schema
     bootstrap_ci.py expects.

Refinement variants (paper-worthy mini-ablation):
  V1 (default): E = direction × relevance      (∈ [−2, +2])
                W = directness / 2             (∈ [0, 1])
                numeric_temporal mismatch → E = −|E|;  match → W *= 1.2 (capped)
  V2:          E = direction × relevance × directness/2   (∈ [−2, +2])
               W = original primary W                     (∈ [0, 1])
  V3:          E = direction × min(directness, relevance)  (∈ [−2, +2])
               W = directness × relevance / 4              (∈ [0, 1])
  V4:          E = sign(direction) × original E if signs agree else original E
                                                           (∈ [−2, +2])
               W = original W × max(directness, relevance) / 2

See the paper's §4-axis Refinement section for the mathematical formulation.

Usage:
    python3 flat_dst_4axis.py \\
        --scored-4axis  results/scores_averitec_thr060/gold/scored_triples_gold_4axis.csv \\
        --gbf-csv       results/scores_averitec_thr060/gold/kg_comparison_result_gold_dst_20260715_195612.csv \\
        --mode          gold \\
        --output-dir    results/scores_averitec_thr060/gold/flat_dst_4axis \\
        --variant       V1

    # Then compare via bootstrap:
    python3 src/pipeline/m3_fact_check/bootstrap_ci.py \\
        --label-a FlatDST-4axis-V1 --file-a <the flatDST4axis output CSV> \\
        --label-b FlatDST-2axis    --file-b <existing Flat DST 2-axis prediction CSV> \\
        --output-dir results/scores_averitec_thr060/gold/flat_dst_4axis/bootstrap_ci \\
        --n-resamples 2000
"""
from __future__ import annotations
import argparse
import csv
import os
from datetime import datetime
from typing import Dict, List, Tuple

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


# ------------------------------------------------------------------
# L2 BBA + Yager — identical to the paper's flat GBF math
# ------------------------------------------------------------------
def bba_l2(E: float, W: float) -> Tuple[float, float, float]:
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0,  min(1.0, float(W)))
    m_C = ((max( E, 0.0) / 2.0) ** 2) * W
    m_R = ((max(-E, 0.0) / 2.0) ** 2) * W
    return m_C, m_R, 1.0 - m_C - m_R


def yager(bbas: List[Tuple[float, float, float]]) -> Dict[str, float]:
    if not bbas:
        return {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0}
    s_C = s_R = s_th = 1.0
    for m_C, m_R, m_theta in bbas:
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
    K = 1.0 - s_C - s_R + s_th
    return {"m_C": s_C - s_th, "m_R": s_R - s_th, "m_theta": s_th + K}


def decide(fused: Dict[str, float]) -> str:
    v_C, v_R, v_NEI = fused["m_C"], fused["m_R"], fused["m_theta"]
    if v_C >= v_R and v_C >= v_NEI: return "CONFIRMED"
    if v_R >= v_C and v_R >= v_NEI: return "REJECTED"
    return NEI


# ------------------------------------------------------------------
# 4-axis refinement — pure arithmetic, no LLM calls
# ------------------------------------------------------------------
def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _parse(row: Dict) -> Tuple[float, int, int, int, str]:
    """Extract the numeric axes + numeric_temporal from a 4-axis CSV row.
    Falls back to safe defaults on missing/malformed data."""
    try:    E0 = float(row.get("score",    0.0) or 0.0)
    except: E0 = 0.0
    try:    W0 = float(row.get("strength", 0.0) or 0.0)
    except: W0 = 0.0
    try:    direction  = int(float(row.get("direction",   0)))
    except: direction  = 0
    try:    directness = int(float(row.get("directness",  0)))
    except: directness = 0
    try:    relevance  = int(float(row.get("relevance",   0)))
    except: relevance  = 0
    nt = str(row.get("numeric_temporal", "na")).strip().lower()
    if nt not in {"na", "match", "mismatch", "partial"}:
        nt = "na"
    # Clamp axes to their valid ranges
    direction  = max(-1, min(1, direction))
    directness = max(0, min(2, directness))
    relevance  = max(0, min(2, relevance))
    return E0, W0, direction, directness, relevance, nt


def refine_V1(row: Dict) -> Tuple[float, float]:
    """V1 (default): E = direction × relevance, W = directness / 2.
    numeric_temporal: mismatch flips E to negative; match boosts W by 20%.
    """
    _E0, _W0, d, dr, rv, nt = _parse(row)
    E = float(d) * float(rv)              # ∈ [-2, +2]
    W = float(dr) / 2.0                   # ∈ {0, 0.5, 1.0}
    if nt == "mismatch":
        E = -abs(E)
    elif nt == "match":
        W = _clamp(W * 1.2, 0.0, 1.0)
    return E, W


def refine_V2(row: Dict) -> Tuple[float, float]:
    """V2: E = direction × relevance × directness/2, W = original primary W."""
    E0, W0, d, dr, rv, nt = _parse(row)
    E = float(d) * float(rv) * (float(dr) / 2.0)
    W = W0
    if nt == "mismatch":
        E = -abs(E)
    return E, W


def refine_V3(row: Dict) -> Tuple[float, float]:
    """V3 (max-conservative): E = direction × min(directness, relevance),
    W = directness × relevance / 4."""
    E0, W0, d, dr, rv, nt = _parse(row)
    E = float(d) * float(min(dr, rv))
    W = float(dr) * float(rv) / 4.0
    if nt == "mismatch":
        E = -abs(E)
    return E, W


def refine_V4(row: Dict) -> Tuple[float, float]:
    """V4 (direction-preserving): keep original E; flip sign only if
    direction disagrees. Scale original W by max(directness, relevance) / 2.
    """
    E0, W0, d, dr, rv, nt = _parse(row)
    E = E0
    if d != 0 and (d > 0) != (E0 > 0) and E0 != 0:
        E = -E0
    W = W0 * (float(max(dr, rv)) / 2.0)
    if nt == "mismatch":
        E = -abs(E)
    return E, W


_VARIANTS = {"V1": refine_V1, "V2": refine_V2, "V3": refine_V3, "V4": refine_V4}


# ------------------------------------------------------------------
# I/O + main
# ------------------------------------------------------------------
def load_scored_4axis(path: str) -> List[Dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def load_gbf_template(path: str) -> List[Dict]:
    """Reference CSV that provides claim ordering + human_verdict +
    without_kg_verdict for Hybrid fallback. Any kg_comparison_result_*_dst_*.csv
    works as a template."""
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored-4axis", required=True,
                    help="Path to scored_triples_{mode}_4axis.csv")
    ap.add_argument("--gbf-csv",      required=True,
                    help="Template kg_comparison_result_*_dst_*.csv "
                         "(for human_verdict + without_kg_verdict columns)")
    ap.add_argument("--mode",         required=True, choices=["docs", "gold", "answer"])
    ap.add_argument("--output-dir",   required=True)
    ap.add_argument("--variant",      default="V1", choices=list(_VARIANTS.keys()),
                    help="4-axis refinement variant (default: V1)")
    ap.add_argument("--emit-refined-csv", action="store_true", default=True,
                    help="Also write scored_triples_{mode}_4axis_refined.csv "
                         "as a drop-in replacement for the primary CSV.")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)
    refine_fn = _VARIANTS[args.variant]

    # 1) Refine (E, W) per row
    rows = load_scored_4axis(args.scored_4axis)
    refined_rows: List[Dict] = []
    per_claim: Dict[str, List[Tuple[float, float]]] = {}
    for r in rows:
        cid = r.get("claim_id", "").strip()
        if not cid:
            continue
        E, W = refine_fn(r)
        rr = dict(r)
        rr["score"], rr["strength"] = f"{E:.4f}", f"{W:.4f}"
        refined_rows.append(rr)
        per_claim.setdefault(cid, []).append((E, W))

    # 2) Optional: write refined scored_triples CSV
    if args.emit_refined_csv:
        refined_path = os.path.join(
            args.output_dir,
            f"scored_triples_{args.mode}_4axis_refined_{args.variant}_{ts}.csv"
        )
        with open(refined_path, "w", newline="") as f:
            fld = list(rows[0].keys())
            w = csv.DictWriter(f, fieldnames=fld)
            w.writeheader()
            for r in refined_rows:
                w.writerow({k: r.get(k, "") for k in fld})
        print(f"[flat-dst-4axis] wrote refined triples: {refined_path}")

    # 3) Apply Yager per claim, emit prediction CSV
    gbf = load_gbf_template(args.gbf_csv)
    out_rows = []
    for r in gbf:
        cid = r.get("claim_id", "").strip()
        polar = [(e, w) for (e, w) in per_claim.get(cid, []) if e != 0 and w > 0]
        if polar:
            bbas = [bba_l2(e, w) for (e, w) in polar]
            verdict = decide(yager(bbas))
        else:
            verdict = NEI
        hv = r.get("human_verdict", "")
        av = r.get("answer_verdict", "")
        wkv = r.get("without_kg_verdict", "") or NEI
        # Hybrid variant: DST verdict if not NEI, else Vanilla-LLM fallback
        hybrid_verdict = verdict if verdict != NEI else wkv
        out_rows.append({
            "claim_id":                     cid,
            "claim":                        r.get("claim", ""),
            "answer":                       r.get("answer", ""),
            "answer_verdict":               av,
            "human_verdict":                hv,
            "without_kg_verdict":           wkv,
            "with_kg_verdict":              verdict,
            "with_kg_verdict_hybrid":       hybrid_verdict,
            "with_kg_vs_human_is_correct":  (verdict == hv) if hv else "",
            "with_kg_vs_answer_is_correct": (verdict == av) if av else "",
        })

    pred_path = os.path.join(
        args.output_dir,
        f"kg_comparison_result_{args.mode}_flatDST4axis_{args.variant}_{ts}.csv"
    )
    with open(pred_path, "w", newline="") as f:
        fld = list(out_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fld)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    print(f"[flat-dst-4axis] wrote predictions:  {pred_path}")

    # 4) Quick metrics on the prediction
    CLASSES = ("CONFIRMED", "REJECTED", NEI)
    for label, col in [("Flat-DST-4axis-Pure",   "with_kg_verdict"),
                       ("Flat-DST-4axis-Hybrid", "with_kg_verdict_hybrid")]:
        v = [r for r in out_rows if r["human_verdict"] not in ("", "ERROR")]
        n = len(v)
        if n == 0: continue
        corr = sum(1 for r in v if r[col] == r["human_verdict"])
        macf1 = 0.0
        for cls in CLASSES:
            tp = sum(1 for r in v if r[col] == cls and r["human_verdict"] == cls)
            fp = sum(1 for r in v if r[col] == cls and r["human_verdict"] != cls)
            fn = sum(1 for r in v if r[col] != cls and r["human_verdict"] == cls)
            p  = tp/(tp+fp) if (tp+fp) else 0.0
            rc = tp/(tp+fn) if (tp+fn) else 0.0
            f  = 2*p*rc/(p+rc) if (p+rc) else 0.0
            macf1 += f
        print(f"[flat-dst-4axis]  {label}  variant={args.variant}  n={n}  "
              f"acc={100*corr/n:.2f}%  macF1={100*macf1/len(CLASSES):.2f}%")


if __name__ == "__main__":
    main()
