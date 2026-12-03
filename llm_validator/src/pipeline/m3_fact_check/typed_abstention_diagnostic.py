#!/usr/bin/env python3
"""
typed_abstention_diagnostic.py
------------------------------
Diagnostic script for the *typed abstention* idea: does the Yager conflict
mass K decompose informatively from the ignorance mass m(Θ)?

Yager's rule as used in the paper absorbs conflict K into m(Θ):
    m(Θ) := m(Θ)_pure + K
This collapses two structurally different failure modes:
    * INSUFFICIENT (high m(Θ)_pure): not enough evidence
    * CONFLICTED   (high K):         polar evidence pointing both ways

AVeriTeC's original human labels include four classes:
    supported / refuted / not_enough_evidence / conflicting_evidence-cherrypicking
The current pipeline collapses the last two into NEI. That means:
    (a) we CAN evaluate a typed abstention against gold labels
    (b) we've been HIDING a paper contribution by collapsing

This diagnostic answers three questions, using ONLY existing files (no LLM calls):
    Q1. What is the distribution of (K, m(Θ)_pure) on our current NEI claims?
    Q2. On AVeriTeC's 4-way gold labels, does high K align with
        `conflicting_evidence/cherrypicking`?
    Q3. If yes, what precision/recall does a K-threshold decision achieve?

Outputs one CSV per claim (`typed_masses_{mode}.csv`) and a summary report
(`typed_abstention_report_{mode}.txt`) with the distribution, confusion matrix,
and precision/recall for CONFLICTED.

Usage:
    python3 typed_abstention_diagnostic.py \\
        --scored-triples results/scores_averitec_baseline_rescored_indirect/gold/scored_triples_gold.csv \\
        --gbf-csv        results/scores_averitec_thr060/gold/kg_comparison_result_gold_dst_20260715_195612.csv \\
        --human-eval-csv src/pipeline/m3_fact_check/human_eval.csv \\
        --mode           gold \\
        --output-dir     results/typed_abstention_diagnostic/gold

The default row-order mapping (row-index in human_eval.csv = claim_id, 0-based)
matches the paper's HUMAN_EVAL_LABEL_MAP convention.
"""
from __future__ import annotations
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# 4-way frame — un-collapse the paper's 3-way NEI
CONF     = "CONFIRMED"
REJ      = "REJECTED"
INSUFF   = "INSUFFICIENT_EVIDENCE"
CONFLICT = "CONFLICTING_EVIDENCE"

CLASSES_4WAY = (CONF, REJ, INSUFF, CONFLICT)

# AVeriTeC → 4-way mapping (recovers the paper's collapse)
AVERITEC_LABEL_MAP = {
    "supported":                              CONF,
    "refuted":                                REJ,
    "not enough evidence":                    INSUFF,
    "conflicting evidence/cherrypicking":     CONFLICT,
    # Also allow the collapsed-NEI form as fallback
    "insufficient_evidence-conflicting_evidence": INSUFF,  # ambiguous — treat as INSUFF
}


# ------------------------------------------------------------------
# L2 BBA + Yager, keeping K and m(Θ)_pure SEPARATE (this is the whole point)
# ------------------------------------------------------------------
def bba_l2(E: float, W: float) -> Tuple[float, float, float]:
    """Same L2 BBA as the paper's Flat DST."""
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0,  min(1.0, float(W)))
    m_C = ((max( E, 0.0) / 2.0) ** 2) * W
    m_R = ((max(-E, 0.0) / 2.0) ** 2) * W
    return m_C, m_R, 1.0 - m_C - m_R


def yager_typed(bbas: List[Tuple[float, float, float]]
                ) -> Tuple[float, float, float, float]:
    """
    Yager combination but keeping K SEPARATE from m(Θ).

    Standard Yager (as used in the paper):
        m(Θ) := s_Θ + K
    Typed Yager (this function):
        m_C = s_C - s_Θ
        m_R = s_R - s_Θ
        m_Θ_pure = s_Θ         ← ignorance ONLY, no conflict absorbed
        K = 1 - s_C - s_R + s_Θ ← conflict mass, tracked separately

    Returns (m_C, m_R, m_Θ_pure, K).  Sum ≈ 1 modulo floating-point.
    """
    if not bbas:
        return (0.0, 0.0, 1.0, 0.0)
    s_C = s_R = s_th = 1.0
    for m_C, m_R, m_theta in bbas:
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
    K = max(0.0, 1.0 - s_C - s_R + s_th)
    m_C_out = max(0.0, s_C - s_th)
    m_R_out = max(0.0, s_R - s_th)
    return (m_C_out, m_R_out, s_th, K)


def decide_typed(m_C: float, m_R: float, m_th_pure: float, K: float,
                 tau_conflict: Optional[float] = None) -> str:
    """
    4-way decision from the four masses.

    Default: arg-max of the four. Alternative (with tau_conflict): CONFLICT
    fires whenever K > tau_conflict AND K > 0.5 * max(m_C, m_R).
    """
    if tau_conflict is not None:
        if K > tau_conflict and K > 0.5 * max(m_C, m_R, 1e-9):
            return CONFLICT
    scores = {CONF: m_C, REJ: m_R, INSUFF: m_th_pure, CONFLICT: K}
    return max(scores, key=lambda k: scores[k])


# ------------------------------------------------------------------
# Loaders
# ------------------------------------------------------------------
def load_scored_by_claim(scored_csv: str) -> Dict[str, List[Tuple[float, float]]]:
    """Return {claim_id: [(E, W), ...]}."""
    per: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for r in csv.DictReader(open(scored_csv)):
        cid = r.get("claim_id", "").strip()
        if not cid: continue
        try:
            E = float(r.get("score",    0.0) or 0.0)
            W = float(r.get("strength", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        per[cid].append((E, W))
    return per


def load_gbf_rows(gbf_csv: str) -> List[Dict]:
    return list(csv.DictReader(open(gbf_csv)))


def load_human_eval_4way(human_csv: str) -> Dict[int, str]:
    """
    Row-index → 4-way AVeriTeC label. Matches HUMAN_EVAL_LABEL_MAP row-order
    convention from bayesian_threshold_sensitivity.py.
    Handles CR/LF endings, single-column CSV, mixed case, and unknown labels.
    """
    out: Dict[int, str] = {}
    with open(human_csv, newline="") as f:
        for row_idx, row in enumerate(csv.reader(f)):
            if not row: continue
            raw = row[0].strip().lower().replace("\r", "")
            mapped = AVERITEC_LABEL_MAP.get(raw)
            if mapped:
                out[row_idx] = mapped
    return out


# ------------------------------------------------------------------
# Diagnostics
# ------------------------------------------------------------------
def compute_4way_metrics(pred: List[str], gold: List[str]) -> Dict:
    """Per-class + macro-F1 for the 4-way frame."""
    metrics: Dict = {"per_class": {}, "macro_f1": 0.0}
    f1s = []
    for cls in CLASSES_4WAY:
        tp = sum(1 for p, g in zip(pred, gold) if p == cls and g == cls)
        fp = sum(1 for p, g in zip(pred, gold) if p == cls and g != cls)
        fn = sum(1 for p, g in zip(pred, gold) if p != cls and g == cls)
        p  = tp/(tp+fp) if (tp+fp) else 0
        r  = tp/(tp+fn) if (tp+fn) else 0
        f  = 2*p*r/(p+r) if (p+r) else 0
        metrics["per_class"][cls] = {"P": p, "R": r, "F1": f,
                                     "tp": tp, "fp": fp, "fn": fn,
                                     "support": tp + fn}
        f1s.append(f)
    metrics["macro_f1"] = sum(f1s) / len(f1s) if f1s else 0.0
    metrics["accuracy"] = sum(1 for p, g in zip(pred, gold) if p == g) / max(len(pred), 1)
    return metrics


def histogram(values: List[float], n_bins: int = 10, lo: float = 0.0, hi: float = 1.0) -> List[Tuple[float, float, int]]:
    """Return [(bin_lo, bin_hi, count)]."""
    if not values: return []
    step = (hi - lo) / n_bins
    counts = [0] * n_bins
    for v in values:
        idx = min(n_bins - 1, max(0, int((v - lo) / step)))
        counts[idx] += 1
    return [(lo + i*step, lo + (i+1)*step, counts[i]) for i in range(n_bins)]


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored-triples", required=True)
    ap.add_argument("--gbf-csv",        required=True,
                    help="kg_comparison_result_*_dst_*.csv (for claim_id ordering and human_verdict)")
    ap.add_argument("--human-eval-csv", required=True,
                    help="src/pipeline/m3_fact_check/human_eval.csv (row-index = claim_id, 4-way labels)")
    ap.add_argument("--mode",           required=True, choices=["docs", "gold", "answer"])
    ap.add_argument("--output-dir",     required=True)
    ap.add_argument("--tau-conflict",   type=float, default=None,
                    help="If set, CONFLICT fires when K > tau AND K > 0.5*max(m_C,m_R). "
                         "Default: pure arg-max over (m_C, m_R, m_Θ_pure, K).")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    scored = load_scored_by_claim(args.scored_triples)
    gbf    = load_gbf_rows(args.gbf_csv)
    human_4way = load_human_eval_4way(args.human_eval_csv)

    print(f"[typed-abstention {args.mode}]  scored: {len(scored)} claims | "
          f"gbf: {len(gbf)} rows | human 4-way labels: {len(human_4way)}")

    # Per-claim diagnostic rows
    diagnostic_rows: List[Dict] = []
    K_all: List[float] = []
    K_by_current_verdict: Dict[str, List[float]] = defaultdict(list)
    K_by_4way_human: Dict[str, List[float]] = defaultdict(list)
    m_theta_by_current_nei: List[Tuple[float, float]] = []  # (m_Θ_pure, K) on current-NEI-verdict claims

    for row_idx, r in enumerate(gbf):
        cid = r.get("claim_id", "").strip()
        # 4-way human label: try row-index into human_eval.csv first, then fall
        # back to the collapsed human_verdict column.
        try:
            cid_int = int(cid)
        except ValueError:
            cid_int = row_idx
        h4 = human_4way.get(cid_int)
        if h4 is None:
            # Fall back to gbf's human_verdict column (already collapsed)
            hv_raw = (r.get("human_verdict", "") or "").strip().lower()
            h4 = AVERITEC_LABEL_MAP.get(hv_raw, "UNKNOWN")

        current_verdict = (r.get("with_kg_verdict", "") or "").strip()

        # Compute the four masses via typed Yager
        polar = [(E, W) for (E, W) in scored.get(cid, []) if abs(E) > 0 and W > 0]
        if polar:
            bbas = [bba_l2(E, W) for (E, W) in polar]
            m_C, m_R, m_th_pure, K = yager_typed(bbas)
        else:
            m_C = m_R = 0.0; m_th_pure = 1.0; K = 0.0

        pred_4way = decide_typed(m_C, m_R, m_th_pure, K, tau_conflict=args.tau_conflict)

        diagnostic_rows.append({
            "claim_id":         cid,
            "human_4way":       h4,
            "current_verdict":  current_verdict,
            "pred_4way":        pred_4way,
            "m_C":              round(m_C, 4),
            "m_R":              round(m_R, 4),
            "m_theta_pure":     round(m_th_pure, 4),
            "K":                round(K, 4),
            "n_polar_triples":  len(polar),
        })
        K_all.append(K)
        K_by_current_verdict[current_verdict].append(K)
        K_by_4way_human[h4].append(K)
        # For Q1: on claims currently verdicted NEI, what does (m_Θ_pure, K) look like?
        if "INSUFFICIENT" in current_verdict:
            m_theta_by_current_nei.append((m_th_pure, K))

    # ---------- Write per-claim CSV ----------
    csv_path = os.path.join(args.output_dir, f"typed_masses_{args.mode}_{ts}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diagnostic_rows[0].keys()))
        w.writeheader()
        w.writerows(diagnostic_rows)

    # ---------- Q1: distribution of K across all claims ----------
    K_hist = histogram(K_all, n_bins=10, lo=0.0, hi=1.0)
    m_th_nei = [t[0] for t in m_theta_by_current_nei]
    K_nei    = [t[1] for t in m_theta_by_current_nei]
    m_th_hist = histogram(m_th_nei, n_bins=10, lo=0.0, hi=1.0)
    K_nei_hist = histogram(K_nei, n_bins=10, lo=0.0, hi=1.0)

    # ---------- Q2: K distribution by 4-way human label ----------
    K_mean_by_human = {h: (sum(vs)/len(vs) if vs else 0.0, len(vs))
                       for h, vs in K_by_4way_human.items()}

    # ---------- Q3: how well does K predict CONFLICTED gold label? ----------
    # Sweep the tau_conflict threshold and compute P/R for CONFLICTED
    tau_sweep = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    conflict_pr = []
    gold_conflict_ids = set(i for i, d in enumerate(diagnostic_rows) if d["human_4way"] == CONFLICT)
    for tau in tau_sweep:
        pred_ids = set(i for i, d in enumerate(diagnostic_rows) if d["K"] > tau)
        tp = len(pred_ids & gold_conflict_ids)
        fp = len(pred_ids - gold_conflict_ids)
        fn = len(gold_conflict_ids - pred_ids)
        p = tp/(tp+fp) if (tp+fp) else 0
        r = tp/(tp+fn) if (tp+fn) else 0
        f = 2*p*r/(p+r) if (p+r) else 0
        conflict_pr.append((tau, len(pred_ids), tp, fp, fn, p, r, f))

    # ---------- 4-way arg-max metrics ----------
    valid_rows = [d for d in diagnostic_rows if d["human_4way"] in CLASSES_4WAY]
    preds_all = [d["pred_4way"] for d in valid_rows]
    gold_all  = [d["human_4way"] for d in valid_rows]
    m4 = compute_4way_metrics(preds_all, gold_all)

    # 4-way confusion matrix
    confusion = defaultdict(int)
    for p, g in zip(preds_all, gold_all):
        confusion[(g, p)] += 1

    # ---------- Write summary report ----------
    report_path = os.path.join(args.output_dir, f"typed_abstention_report_{args.mode}_{ts}.txt")
    with open(report_path, "w") as f:
        f.write("TYPED-ABSTENTION DIAGNOSTIC\n")
        f.write("=" * 78 + "\n")
        f.write(f"Mode: {args.mode}   Total claims: {len(diagnostic_rows)}   "
                f"With 4-way gold: {len(valid_rows)}\n")
        f.write(f"tau_conflict: {args.tau_conflict}\n\n")

        f.write("Q1. Distribution of conflict mass K across ALL claims\n")
        f.write("-" * 78 + "\n")
        for lo, hi, c in K_hist:
            bar = "█" * (c * 40 // max(max(cnt for _,_,cnt in K_hist), 1))
            f.write(f"  [{lo:.2f}, {hi:.2f})  {c:5d}  {bar}\n")

        f.write("\nQ1b. m(Θ)_pure vs K on currently-NEI-verdicted claims  "
                f"(n={len(m_theta_by_current_nei)})\n")
        f.write("-" * 78 + "\n")
        f.write("  m(Θ)_pure distribution:\n")
        for lo, hi, c in m_th_hist:
            f.write(f"    [{lo:.2f}, {hi:.2f})  {c}\n")
        f.write("  K distribution on same claims:\n")
        for lo, hi, c in K_nei_hist:
            f.write(f"    [{lo:.2f}, {hi:.2f})  {c}\n")
        n_high_K_nei = sum(1 for k in K_nei if k > 0.10)
        f.write(f"  Fraction of NEI-verdicted claims with K > 0.10: "
                f"{100*n_high_K_nei/max(len(K_nei),1):.1f}%\n")
        f.write(f"  → If > 10%: CONFLICTED is a real category worth reporting.\n\n")

        f.write("Q2. Mean K by AVeriTeC 4-way gold label\n")
        f.write("-" * 78 + "\n")
        for h in CLASSES_4WAY:
            mean_K, n = K_mean_by_human.get(h, (0.0, 0))
            f.write(f"  {h:24s}  n={n:4d}   mean K = {mean_K:.4f}\n")
        u_n = K_mean_by_human.get("UNKNOWN", (0.0, 0))
        f.write(f"  {'UNKNOWN (unmapped label)':24s}  n={u_n[1]:4d}   mean K = {u_n[0]:.4f}\n")
        f.write("  → If mean K on CONFLICTING_EVIDENCE > 2× mean K on other classes, "
                "K aligns with the human 4-way conflict label.\n\n")

        f.write("Q3. Precision/Recall of K>tau as CONFLICTED detector against "
                "gold label\n")
        f.write("-" * 78 + "\n")
        f.write(f"  {'tau':>5s}  {'n_pred':>7s}  {'tp':>5s}  {'fp':>5s}  {'fn':>5s}  "
                f"{'P':>6s}  {'R':>6s}  {'F1':>6s}\n")
        for (tau, n_pred, tp, fp, fn, p, r, f_1) in conflict_pr:
            f.write(f"  {tau:>5.2f}  {n_pred:>7d}  {tp:>5d}  {fp:>5d}  {fn:>5d}  "
                    f"{100*p:>5.1f}%  {100*r:>5.1f}%  {100*f_1:>5.1f}%\n")
        f.write("  → If best F1 > 30% at any tau, CONFLICTED is a paper contribution "
                "(quantitatively evaluable).\n\n")

        f.write("Q4. 4-way arg-max metrics (current typed decision)\n")
        f.write("-" * 78 + "\n")
        f.write(f"  Accuracy: {100*m4['accuracy']:.2f}%   Macro-F1: {100*m4['macro_f1']:.2f}%\n")
        for cls in CLASSES_4WAY:
            s = m4["per_class"][cls]
            f.write(f"  {cls:24s}  P={100*s['P']:6.2f}%  R={100*s['R']:6.2f}%  "
                    f"F1={100*s['F1']:6.2f}%  support={s['support']}\n")

        f.write("\nQ4b. Confusion matrix (row=human_4way, col=pred_4way)\n")
        f.write("-" * 78 + "\n")
        col_hdr = "  " + " " * 24 + "".join(f"{c[:8]:>10s}" for c in CLASSES_4WAY) + "\n"
        f.write(col_hdr)
        for g in CLASSES_4WAY:
            f.write(f"  {g:24s}")
            for p in CLASSES_4WAY:
                f.write(f"{confusion.get((g,p), 0):>10d}")
            f.write("\n")

        f.write("\nInterpretation checklist:\n")
        f.write("-" * 78 + "\n")
        f.write("  [ ] If Q1b > 10% of NEI-verdicted claims have K > 0.10: CONFLICTED IS REAL\n")
        f.write("  [ ] If Q2 mean K on gold-CONFLICTING > 2× other classes: K IS DIAGNOSTIC\n")
        f.write("  [ ] If Q3 best F1 > 30%: TYPED ABSTENTION IS EVALUABLE (headline claim)\n")
        f.write("  [ ] If Q4 macro-F1 > 3-way baseline: 4-way IS PAPER CONTRIBUTION\n\n")

    print(f"[typed-abstention {args.mode}] wrote:\n  {csv_path}\n  {report_path}")
    print()
    print("Preview of key numbers:")
    print(f"  Total claims: {len(diagnostic_rows)}   with 4-way gold: {len(valid_rows)}")
    print(f"  Currently-NEI-verdicted claims with K > 0.10: "
          f"{100*sum(1 for k in K_nei if k > 0.10)/max(len(K_nei),1):.1f}%")
    print(f"  Mean K on gold=CONFLICTING_EVIDENCE: "
          f"{K_mean_by_human.get(CONFLICT, (0.0,0))[0]:.4f} "
          f"(n={K_mean_by_human.get(CONFLICT, (0.0,0))[1]})")
    print(f"  Mean K on gold=INSUFFICIENT_EVIDENCE: "
          f"{K_mean_by_human.get(INSUFF, (0.0,0))[0]:.4f} "
          f"(n={K_mean_by_human.get(INSUFF, (0.0,0))[1]})")
    print(f"  4-way arg-max acc: {100*m4['accuracy']:.2f}%   macF1: {100*m4['macro_f1']:.2f}%")
    print("  Full detail in report file.")


if __name__ == "__main__":
    main()
