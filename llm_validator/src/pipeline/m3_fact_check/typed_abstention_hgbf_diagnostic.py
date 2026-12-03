#!/usr/bin/env python3
"""
typed_abstention_hgbf_diagnostic.py
-----------------------------------
Same idea as typed_abstention_diagnostic.py but computes K and m(Θ)_pure at
the ROOT of the H-GBF-DST DAG (compound + orphan-leaf BBAs), not on the flat
per-triple pool.

Why this matters: H-GBF-DST's compound nodes AGGREGATE polar mass. When one
compound supports (e.g., conjunction with polarity_hint=supports) AND another
refutes (e.g., negation_by_absence), the root Yager combines two strong
opposing BBAs → K should be much higher than the flat-triple version, where
individual triple BBAs are usually weak enough that conflict absorbs into
ignorance.

Prediction: on gold-CONFLICTING claims, H-GBF-DST produces sharper K than
Flat DST. If confirmed, typed abstention becomes classifier-sharper at the
hierarchical layer.

Runs on existing group-id cache — NO new LLM calls. Reuses hgbf_dst.py
mathematics; monkey-patches nothing.

Usage:
    python3 typed_abstention_hgbf_diagnostic.py \\
        --scored-triples results/scores_averitec_thr060/gold/scored_triples_gold_4axis.csv \\
        --gbf-csv        results/scores_averitec_thr060/gold/kg_comparison_result_gold_dst_20260715_195612.csv \\
        --group-id-cache results/graphical_GBF-DST/gold_thr060_4axis/group_id_cache_gold.json \\
        --human-eval-csv src/pipeline/m3_fact_check/human_eval.csv \\
        --mode           gold \\
        --output-dir     results/typed_abstention_diagnostic/gold_hgbf
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# ------------------------------------------------------------------
# Import the H-GBF-DST math without modifying it
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_HGBF = os.path.join(_HERE, "graphical_GBF-DST")
if _HGBF not in sys.path:
    sys.path.insert(0, _HGBF)
from hgbf_dst import (   # noqa: E402
    EvidentialDAG, TripleLeaf, CompoundNode, bba_l2,
)

# 4-way frame
CONF     = "CONFIRMED"
REJ      = "REJECTED"
INSUFF   = "INSUFFICIENT_EVIDENCE"
CONFLICT = "CONFLICTING_EVIDENCE"
CLASSES_4WAY = (CONF, REJ, INSUFF, CONFLICT)

AVERITEC_LABEL_MAP = {
    "supported":                              CONF,
    "refuted":                                REJ,
    "not enough evidence":                    INSUFF,
    "conflicting evidence/cherrypicking":     CONFLICT,
    "insufficient_evidence-conflicting_evidence": INSUFF,
}


# ------------------------------------------------------------------
# Typed Yager at the H-GBF-DST root
# ------------------------------------------------------------------
def yager_typed(bbas: List[Tuple[float, float, float]]
                ) -> Tuple[float, float, float, float]:
    """Same Yager math as hgbf_dst.yager(), but return K separately from
    m(Θ)_pure instead of absorbing K into m(Θ)."""
    if not bbas:
        return (0.0, 0.0, 1.0, 0.0)
    s_C = s_R = s_th = 1.0
    for m_C, m_R, m_theta in bbas:
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
    K = max(0.0, 1.0 - s_C - s_R + s_th)
    return (max(0.0, s_C - s_th), max(0.0, s_R - s_th), s_th, K)


def evaluate_typed(dag: EvidentialDAG) -> Tuple[float, float, float, float, int, int]:
    """
    Evaluate the DAG bottom-up (same as dag.evaluate()) but apply yager_typed
    at the root instead of yager. Returns (m_C, m_R, m_theta_pure, K,
    n_compounds, n_orphans).
    """
    memo: Dict[str, Tuple[float, float, float]] = {}
    compound_bbas: List[Tuple[float, float, float]] = []
    for c in dag.compounds:
        compound_bbas.append(dag._eval_node(c.id, memo))
    consumed = dag._consumed_leaf_ids()
    orphan_bbas: List[Tuple[float, float, float]] = []
    for t in dag.leaves:
        if t.id in consumed:
            continue
        orphan_bbas.append(dag._eval_node(t.id, memo))
    root_children = compound_bbas + orphan_bbas
    m_C, m_R, m_th_pure, K = yager_typed(root_children)
    return (m_C, m_R, m_th_pure, K, len(compound_bbas), len(orphan_bbas))


def decide_typed(m_C: float, m_R: float, m_th_pure: float, K: float,
                 tau_conflict: Optional[float] = None) -> str:
    if tau_conflict is not None:
        if K > tau_conflict and K > 0.5 * max(m_C, m_R, 1e-9):
            return CONFLICT
    scores = {CONF: m_C, REJ: m_R, INSUFF: m_th_pure, CONFLICT: K}
    return max(scores, key=lambda k: scores[k])


# ------------------------------------------------------------------
# Build a DAG per claim from the scored triples + group_id_cache
# ------------------------------------------------------------------
def build_dag_for_claim(claim_id: str, claim_text: str,
                        triples: List[Dict],
                        group_id_result: Dict) -> EvidentialDAG:
    """Same construction logic as run_hgbf_dst.build_dag(), inlined here so
    this diagnostic is self-contained."""
    leaves: List[TripleLeaf] = []
    for i, t in enumerate(triples):
        try:
            E = float(t.get("score",    0.0) or 0.0)
            W = float(t.get("strength", 0.0) or 0.0)
        except (TypeError, ValueError):
            E, W = 0.0, 0.0
        leaves.append(TripleLeaf(
            id=str(i), E=E, W=W,
            subject=t.get("subject", ""),
            predicate=t.get("predicate", ""),
            object=t.get("object", ""),
            polarity=t.get("polarity", ""),
            reasoning=t.get("reasoning", ""),
        ))
    compounds: List[CompoundNode] = []
    for j, c in enumerate(group_id_result.get("compounds", []) or []):
        children_ids = [str(k - 1) for k in c.get("children", []) if 1 <= k <= len(leaves)]
        if not children_ids: continue
        compounds.append(CompoundNode(
            id=f"c{j}",
            type=c.get("type", "conjunction"),
            children=children_ids,
            rationale=c.get("rationale", ""),
            confidence=float(c.get("confidence", 1.0)),
            polarity_hint=c.get("polarity_hint", "supports"),
            E_compound=float(c.get("score", 0.0) or 0.0),
            W_compound=float(c.get("strength", 0.0) or 0.0),
            temporal_relation=c.get("temporal_relation", "") or "",
            temporal_holds=bool(c.get("temporal_holds", True)),
            aggregation_threshold=int(c.get("aggregation_threshold", 1) or 1),
            absence_topical_mass=float(c.get("absence_topical_mass", 0.0) or 0.0),
        ))
    return EvidentialDAG(
        claim_id=claim_id, claim_text=claim_text,
        leaves=leaves, compounds=compounds,
    )


# ------------------------------------------------------------------
# I/O helpers
# ------------------------------------------------------------------
def load_scored_by_claim(scored_csv: str) -> Dict[str, List[Dict]]:
    per: Dict[str, List[Dict]] = defaultdict(list)
    for r in csv.DictReader(open(scored_csv)):
        cid = r.get("claim_id", "").strip()
        if not cid: continue
        per[cid].append(r)
    return per


def load_group_id_cache(cache_path: str) -> Dict[str, Dict]:
    """Cache is keyed on 'claim_id:hash'. We index by claim_id (first segment)."""
    if not os.path.exists(cache_path): return {}
    raw = json.load(open(cache_path))
    by_claim: Dict[str, Dict] = {}
    for key, entry in raw.items():
        cid = key.split(":", 1)[0] if ":" in key else key
        # If multiple entries per claim (shouldn't happen but be safe),
        # keep the one with the most compounds
        prev = by_claim.get(cid)
        if prev is None or len(entry.get("compounds", [])) > len(prev.get("compounds", [])):
            by_claim[cid] = entry
    return by_claim


def load_human_eval_4way(human_csv: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    with open(human_csv, newline="") as f:
        for row_idx, row in enumerate(csv.reader(f)):
            if not row: continue
            raw = row[0].strip().lower().replace("\r", "")
            m = AVERITEC_LABEL_MAP.get(raw)
            if m: out[row_idx] = m
    return out


def load_gbf_rows(gbf_csv: str) -> List[Dict]:
    return list(csv.DictReader(open(gbf_csv)))


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------
def compute_4way_metrics(pred: List[str], gold: List[str]) -> Dict:
    metrics: Dict = {"per_class": {}, "macro_f1": 0.0}
    f1s = []
    for cls in CLASSES_4WAY:
        tp = sum(1 for p, g in zip(pred, gold) if p == cls and g == cls)
        fp = sum(1 for p, g in zip(pred, gold) if p == cls and g != cls)
        fn = sum(1 for p, g in zip(pred, gold) if p != cls and g == cls)
        p  = tp/(tp+fp) if (tp+fp) else 0
        r  = tp/(tp+fn) if (tp+fn) else 0
        f  = 2*p*r/(p+r) if (p+r) else 0
        metrics["per_class"][cls] = {"P": p, "R": r, "F1": f, "support": tp+fn}
        f1s.append(f)
    metrics["macro_f1"] = sum(f1s)/len(f1s) if f1s else 0.0
    metrics["accuracy"] = sum(1 for p, g in zip(pred, gold) if p == g) / max(len(pred), 1)
    return metrics


def histogram(values: List[float], n_bins: int = 10, lo: float = 0.0, hi: float = 1.0):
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
    ap.add_argument("--scored-triples", required=True,
                    help="scored_triples_{mode}_4axis.csv (or plain 2-axis; only score/strength used)")
    ap.add_argument("--gbf-csv",        required=True,
                    help="Primary kg_comparison_result_*_dst_*.csv (for claim order + human_verdict)")
    ap.add_argument("--group-id-cache", required=True,
                    help="group_id_cache_{mode}.json from run_hgbf_dst")
    ap.add_argument("--human-eval-csv", required=True,
                    help="src/pipeline/m3_fact_check/human_eval.csv (4-way AVeriTeC labels by row index)")
    ap.add_argument("--mode",           required=True, choices=["docs", "gold", "answer"])
    ap.add_argument("--output-dir",     required=True)
    ap.add_argument("--tau-conflict",   type=float, default=None,
                    help="If set, CONFLICT fires when K > tau AND K > 0.5*max(m_C, m_R). "
                         "Default: pure arg-max.")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    scored     = load_scored_by_claim(args.scored_triples)
    gbf        = load_gbf_rows(args.gbf_csv)
    group_cache = load_group_id_cache(args.group_id_cache)
    human_4way = load_human_eval_4way(args.human_eval_csv)

    print(f"[hgbf-typed-abstention {args.mode}]  scored: {len(scored)} claims | "
          f"gbf: {len(gbf)} rows | group-id-cache: {len(group_cache)} claims | "
          f"human 4-way labels: {len(human_4way)}", file=sys.stderr)

    diagnostic_rows: List[Dict] = []
    K_all: List[float] = []
    K_by_current_verdict: Dict[str, List[float]] = defaultdict(list)
    K_by_4way_human: Dict[str, List[float]] = defaultdict(list)
    m_theta_by_current_nei: List[Tuple[float, float]] = []
    n_no_compounds = 0

    for row_idx, r in enumerate(gbf):
        cid = r.get("claim_id", "").strip()
        # 4-way human label
        try:
            cid_int = int(cid)
        except ValueError:
            cid_int = row_idx
        h4 = human_4way.get(cid_int) or AVERITEC_LABEL_MAP.get(
            (r.get("human_verdict", "") or "").strip().lower(), "UNKNOWN")

        current_verdict = (r.get("with_kg_verdict", "") or "").strip()

        # Build DAG for this claim
        triples_for_claim = scored.get(cid, [])
        group_id_result = group_cache.get(cid, {"compounds": [], "orphan_triple_ids": []})
        if not group_id_result.get("compounds"):
            n_no_compounds += 1

        dag = build_dag_for_claim(cid, r.get("claim", ""),
                                  triples_for_claim, group_id_result)
        m_C, m_R, m_th_pure, K, n_comps, n_orph = evaluate_typed(dag)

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
            "n_compounds":      n_comps,
            "n_orphan_leaves":  n_orph,
        })
        K_all.append(K)
        K_by_current_verdict[current_verdict].append(K)
        K_by_4way_human[h4].append(K)
        if "INSUFFICIENT" in current_verdict:
            m_theta_by_current_nei.append((m_th_pure, K))

    # ---------- Write per-claim CSV ----------
    csv_path = os.path.join(args.output_dir, f"hgbf_typed_masses_{args.mode}_{ts}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diagnostic_rows[0].keys()))
        w.writeheader(); w.writerows(diagnostic_rows)

    # ---------- Analyse ----------
    K_hist = histogram(K_all)
    K_nei = [k for _, k in m_theta_by_current_nei]
    K_nei_hist = histogram(K_nei)
    m_th_nei = [m for m, _ in m_theta_by_current_nei]
    m_th_hist = histogram(m_th_nei)
    K_mean_by_human = {h: (sum(vs)/len(vs) if vs else 0.0, len(vs))
                       for h, vs in K_by_4way_human.items()}

    tau_sweep = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    gold_conflict_ids = set(i for i, d in enumerate(diagnostic_rows)
                            if d["human_4way"] == CONFLICT)
    conflict_pr = []
    for tau in tau_sweep:
        pred_ids = set(i for i, d in enumerate(diagnostic_rows) if d["K"] > tau)
        tp = len(pred_ids & gold_conflict_ids)
        fp = len(pred_ids - gold_conflict_ids)
        fn = len(gold_conflict_ids - pred_ids)
        p = tp/(tp+fp) if (tp+fp) else 0
        r = tp/(tp+fn) if (tp+fn) else 0
        f = 2*p*r/(p+r) if (p+r) else 0
        conflict_pr.append((tau, len(pred_ids), tp, fp, fn, p, r, f))

    valid_rows = [d for d in diagnostic_rows if d["human_4way"] in CLASSES_4WAY]
    preds_all = [d["pred_4way"] for d in valid_rows]
    gold_all  = [d["human_4way"] for d in valid_rows]
    m4 = compute_4way_metrics(preds_all, gold_all)

    confusion = defaultdict(int)
    for p, g in zip(preds_all, gold_all):
        confusion[(g, p)] += 1

    # ---------- Report ----------
    report_path = os.path.join(args.output_dir, f"hgbf_typed_abstention_report_{args.mode}_{ts}.txt")
    with open(report_path, "w") as f:
        f.write("H-GBF-DST TYPED-ABSTENTION DIAGNOSTIC\n")
        f.write("=" * 78 + "\n")
        f.write(f"Mode: {args.mode}   Total claims: {len(diagnostic_rows)}   "
                f"With 4-way gold: {len(valid_rows)}   "
                f"Claims with no compounds (flat fallback): {n_no_compounds}\n")
        f.write(f"tau_conflict: {args.tau_conflict}\n\n")

        f.write("Q1. Distribution of conflict mass K at H-GBF-DST root (ALL claims)\n")
        f.write("-" * 78 + "\n")
        max_c = max(cnt for _,_,cnt in K_hist) if K_hist else 1
        for lo, hi, c in K_hist:
            bar = "█" * (c * 40 // max(max_c, 1))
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
                f"{100*n_high_K_nei/max(len(K_nei),1):.1f}%\n\n")

        f.write("Q2. Mean K by AVeriTeC 4-way gold label (H-GBF-DST root)\n")
        f.write("-" * 78 + "\n")
        for h in CLASSES_4WAY:
            mk, n = K_mean_by_human.get(h, (0.0, 0))
            f.write(f"  {h:24s}  n={n:4d}   mean K = {mk:.4f}\n")

        f.write("\nQ3. Precision/Recall of K>tau as CONFLICTED detector against gold\n")
        f.write("-" * 78 + "\n")
        f.write(f"  {'tau':>5s}  {'n_pred':>7s}  {'tp':>5s}  {'fp':>5s}  {'fn':>5s}  "
                f"{'P':>6s}  {'R':>6s}  {'F1':>6s}\n")
        for (tau, n_pred, tp, fp, fn, p, r, f_1) in conflict_pr:
            f.write(f"  {tau:>5.2f}  {n_pred:>7d}  {tp:>5d}  {fp:>5d}  {fn:>5d}  "
                    f"{100*p:>5.1f}%  {100*r:>5.1f}%  {100*f_1:>5.1f}%\n")

        f.write("\nQ4. 4-way arg-max metrics (H-GBF-DST typed decision)\n")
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

    print(f"[hgbf-typed-abstention {args.mode}] wrote:\n  {csv_path}\n  {report_path}")
    print()
    print("Preview of key numbers (H-GBF-DST root):")
    print(f"  Total claims: {len(diagnostic_rows)}   with 4-way gold: {len(valid_rows)}")
    print(f"  Claims with NO compounds (fell back to flat Yager): {n_no_compounds}")
    print(f"  Currently-NEI-verdicted claims with K > 0.10: "
          f"{100*sum(1 for k in K_nei if k > 0.10)/max(len(K_nei),1):.1f}%")
    print(f"  Mean K on gold=CONFLICTING: "
          f"{K_mean_by_human.get(CONFLICT, (0.0,0))[0]:.4f} "
          f"(n={K_mean_by_human.get(CONFLICT, (0.0,0))[1]})")
    print(f"  Mean K on gold=INSUFFICIENT: "
          f"{K_mean_by_human.get(INSUFF, (0.0,0))[0]:.4f} "
          f"(n={K_mean_by_human.get(INSUFF, (0.0,0))[1]})")
    print(f"  4-way arg-max acc: {100*m4['accuracy']:.2f}%   macF1: {100*m4['macro_f1']:.2f}%")
    print("  Full detail in report file.")


if __name__ == "__main__":
    main()
