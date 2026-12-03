#!/usr/bin/env python3
"""
retrieval_human_correlation.py
------------------------------
Measures how well each retrieval mode's triples align with the human
verdict, WITHOUT the DST fusion layer.

For each claim c and mode m:
    score_c = Σ_t E_t · W_t                      (signed retrieval polarity)
    naive_verdict_c =
        CONFIRMED  if score_c > +τ
        REJECTED   if score_c < -τ
        NEI        otherwise

Then compares naive_verdict against human_verdict, reporting:
    accuracy, per-class F1, Pearson correlation
    (score encoded as [-2,-1,0,+1,+2] × strength; human encoded as
     -1 for REJECTED, 0 for NEI, +1 for CONFIRMED)

This gives a retrieval-only upper-bound on what any fusion method could
achieve — including flat GBF, H-GBF-DST, LLM-as-judge, or any future
extension. If naive_verdict has X% accuracy vs human, no fusion method
can EXCEED that ceiling without external knowledge outside the KG.

Usage:
    python3 retrieval_human_correlation.py \
        --scored-triples-docs   results/scores_averitec_baseline_rescored_indirect/docs/scored_triples_docs.csv \
        --scored-triples-gold   results/scores_averitec_baseline_rescored_indirect/gold/scored_triples_gold.csv \
        --scored-triples-answer results/scores_averitec_baseline_rescored_indirect/answer/scored_triples_answer.csv \
        --gbf-csv-docs   results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_<ts>.csv \
        --gbf-csv-gold   results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_gold_dst_<ts>.csv \
        --gbf-csv-answer results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_answer_dst_<ts>.csv \
        --output-dir results/graphical_GBF-DST/retrieval_correlation \
        --taus 0.0 0.1 0.25 0.5
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
CLASSES = ("CONFIRMED", "REJECTED", NEI)
HUMAN_ENCODE = {"CONFIRMED": +1.0, "REJECTED": -1.0, NEI: 0.0}


def load_scored(path: str) -> Dict[str, List[Dict]]:
    per: Dict[str, List[Dict]] = defaultdict(list)
    for r in csv.DictReader(open(path)):
        cid = r.get("claim_id", "").strip()
        if not cid: continue
        per[cid].append(r)
    return per


def load_gbf(path: str) -> List[Dict]:
    return list(csv.DictReader(open(path)))


def naive_score_per_claim(triples: List[Dict]) -> float:
    """Sum of E_t * W_t across all retrieved triples for a claim."""
    total = 0.0
    for t in triples:
        try:
            E = float(t.get("score", 0.0) or 0.0)
            W = float(t.get("strength", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        E = max(-2.0, min(2.0, E))
        W = max(0.0,  min(1.0, W))
        total += E * W
    return total


def naive_verdict(score: float, tau: float) -> str:
    if score >  tau: return "CONFIRMED"
    if score < -tau: return "REJECTED"
    return NEI


def per_class_metrics(preds: Dict[str, str], gbf_rows: List[Dict]) -> Dict:
    valid = [r for r in gbf_rows if r.get("human_verdict") not in ("", "ERROR")]
    n = len(valid)
    if n == 0:
        return {"n": 0, "acc": 0.0, "macF1": 0.0, "per_class": {}}
    correct = sum(1 for r in valid if preds.get(r["claim_id"]) == r["human_verdict"])
    per_class = {}
    macf1 = 0.0
    for cls in CLASSES:
        tp = sum(1 for r in valid if preds.get(r["claim_id"]) == cls and r["human_verdict"] == cls)
        fp = sum(1 for r in valid if preds.get(r["claim_id"]) == cls and r["human_verdict"] != cls)
        fn = sum(1 for r in valid if preds.get(r["claim_id"]) != cls and r["human_verdict"] == cls)
        p = tp/(tp+fp) if (tp+fp) else 0
        rc = tp/(tp+fn) if (tp+fn) else 0
        f = 2*p*rc/(p+rc) if (p+rc) else 0
        per_class[cls] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc, "f1": f}
        macf1 += f
    return {"n": n, "acc": 100*correct/n, "macF1": 100*macf1/len(CLASSES),
            "per_class": per_class}


def pearson(xs: List[float], ys: List[float]) -> float:
    """Pearson correlation. Both lists same length; return 0 for degenerate."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n; my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx  = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy  = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def spearman(xs: List[float], ys: List[float]) -> float:
    """Spearman rank correlation."""
    def _rank(vals: List[float]) -> List[float]:
        # average-rank for ties
        idx = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and vals[idx[j + 1]] == vals[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0   # ranks 1-based
            for k in range(i, j + 1):
                ranks[idx[k]] = avg
            i = j + 1
        return ranks
    return pearson(_rank(xs), _rank(ys))


def analyse_mode(mode: str, scored_path: str, gbf_path: str,
                 taus: List[float]) -> Dict:
    scored = load_scored(scored_path)
    gbf = load_gbf(gbf_path)
    valid = [r for r in gbf if r.get("human_verdict") not in ("", "ERROR")]

    # Per-claim retrieval score and human encoded value
    scores_list: List[float] = []
    human_list: List[float] = []
    per_claim_score: Dict[str, float] = {}
    for r in valid:
        cid = r["claim_id"]
        s = naive_score_per_claim(scored.get(cid, []))
        per_claim_score[cid] = s
        scores_list.append(s)
        human_list.append(HUMAN_ENCODE.get(r["human_verdict"], 0.0))

    result: Dict = {
        "mode": mode,
        "n_valid": len(valid),
        "pearson_score_vs_human":  pearson(scores_list, human_list),
        "spearman_score_vs_human": spearman(scores_list, human_list),
        "mean_score_by_human_class": {},
        "per_tau": {},
    }

    # Mean retrieval score conditioned on human class — should differ
    # substantially across classes if retrieval is informative
    for cls in CLASSES:
        vals = [per_claim_score[r["claim_id"]] for r in valid
                if r["human_verdict"] == cls]
        result["mean_score_by_human_class"][cls] = {
            "mean":   (sum(vals) / len(vals)) if vals else 0.0,
            "n":      len(vals),
        }

    # Naive-verdict metrics per threshold
    for tau in taus:
        preds = {cid: naive_verdict(per_claim_score[cid], tau)
                 for cid in per_claim_score}
        m = per_class_metrics(preds, gbf)
        result["per_tau"][f"tau_{tau:.2f}"] = m

    return result


def format_report(results: Dict[str, Dict]) -> str:
    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("Retrieval-Human Correlation Report")
    lines.append("=" * 78)
    lines.append("")
    lines.append("For each mode, we compute a NAIVE retrieval verdict from the per-triple")
    lines.append("(E, W) scores alone (no DST, no LLM fusion):")
    lines.append("    score_c = Σ_t E_t · W_t")
    lines.append("    naive_verdict_c = CONFIRMED / REJECTED / NEI based on ±τ threshold")
    lines.append("")
    lines.append("Accuracy vs human_verdict = retrieval-only upper bound. No fusion")
    lines.append("method can EXCEED this ceiling without external knowledge outside the KG.")
    lines.append("")

    # Summary table
    lines.append(f'{"Mode":8s}  {"n":>4s}  {"Pearson":>8s}  {"Spearman":>9s}   Acc@τ=0.00  Acc@τ=0.10  Acc@τ=0.25  Acc@τ=0.50')
    lines.append("-" * 100)
    for mode, r in results.items():
        row = f'{mode:8s}  {r["n_valid"]:>4d}  {r["pearson_score_vs_human"]:+8.3f}  {r["spearman_score_vs_human"]:+9.3f}'
        for tau_key in ["tau_0.00", "tau_0.10", "tau_0.25", "tau_0.50"]:
            if tau_key in r["per_tau"]:
                row += f'   {r["per_tau"][tau_key]["acc"]:6.2f}%'
            else:
                row += "        n/a"
        lines.append(row)
    lines.append("")

    # Per-mode detail
    for mode, r in results.items():
        lines.append("")
        lines.append(f'--- Mode: {mode} ---')
        lines.append(f'  n valid claims: {r["n_valid"]}')
        lines.append(f'  Pearson (score, human)  = {r["pearson_score_vs_human"]:+.4f}')
        lines.append(f'  Spearman (score, human) = {r["spearman_score_vs_human"]:+.4f}')
        lines.append('  Mean retrieval score conditioned on human verdict:')
        for cls in CLASSES:
            short = {"CONFIRMED": "CONF", "REJECTED": "REJ ", NEI: "NEI "}[cls]
            mc = r["mean_score_by_human_class"][cls]
            lines.append(f'    {short}   mean(Σ E·W) = {mc["mean"]:+.3f}   n={mc["n"]}')

        lines.append('  Per-threshold naive-verdict metrics:')
        for tau_key, m in r["per_tau"].items():
            tau = float(tau_key.split("_")[1])
            lines.append(f'    τ={tau:.2f}   acc={m["acc"]:6.2f}%   macF1={m["macF1"]:6.2f}%')
            for cls, s in m["per_class"].items():
                short = {"CONFIRMED": "CONF", "REJECTED": "REJ ", NEI: "NEI "}[cls]
                lines.append(f'        {short}  P={s["precision"]*100:6.2f}%  '
                             f'R={s["recall"]*100:6.2f}%  F1={s["f1"]*100:6.2f}%')

    lines.append("")
    lines.append("Interpretation:")
    lines.append("  - Pearson/Spearman close to 0 → retrieval barely correlates with human labels")
    lines.append("    → retrieval is noisy or wrong; even a perfect fusion won't recover much")
    lines.append("  - Pearson/Spearman close to +1 → retrieval strongly aligned with human")
    lines.append("    → any reasonable fusion (DST, LLM, etc.) should work well")
    lines.append("  - Mean score by class: if mean(CONF) > 0 and mean(REJ) < 0, retrieval polarity")
    lines.append("    tracks human verdicts on average. Small gaps → weak signal.")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    for mode in ["docs", "gold", "answer"]:
        parser.add_argument(f"--scored-triples-{mode}", type=str, required=True)
        parser.add_argument(f"--gbf-csv-{mode}",        type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--taus", type=float, nargs="+",
                        default=[0.0, 0.1, 0.25, 0.5],
                        help="Thresholds for naive_verdict boundary")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    results: Dict[str, Dict] = {}
    for mode in ["docs", "gold", "answer"]:
        scored_path = getattr(args, f"scored_triples_{mode}")
        gbf_path    = getattr(args, f"gbf_csv_{mode}")
        if not os.path.exists(scored_path):
            print(f"[skip {mode}] scored triples not found: {scored_path}")
            continue
        if not os.path.exists(gbf_path):
            print(f"[skip {mode}] GBF CSV not found: {gbf_path}")
            continue
        print(f"[analyse {mode}] {scored_path}  vs  {gbf_path}")
        results[mode] = analyse_mode(mode, scored_path, gbf_path, args.taus)

    report = format_report(results)
    report_path = os.path.join(args.output_dir, f"retrieval_human_correlation_{ts}.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print("\n" + report)
    print(f"\nWritten: {report_path}")


if __name__ == "__main__":
    main()
