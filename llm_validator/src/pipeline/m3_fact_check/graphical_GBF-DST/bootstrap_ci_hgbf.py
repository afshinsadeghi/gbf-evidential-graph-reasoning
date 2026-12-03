#!/usr/bin/env python3
"""
bootstrap_ci_hgbf.py
--------------------
Paired bootstrap confidence intervals comparing LLM-H-GBF-DST-4axis
against Vanilla-LLM (no-KG) and LLM-as-judge baselines.

Reads three kg_comparison_result_*.csv files:
    --hgbf-csv      : H-GBF-DST result (from run_hgbf_dst.py)
    --vanilla-csv   : Vanilla-LLM result (from make_no_kg_baseline_csv.py)
    --llm-judge-csv : LLM-as-judge result (from run_kg_comparison_*.py --fusion llm_direct)

Produces two comparisons per mode:
    1. H-GBF-DST  vs  Vanilla-LLM
    2. H-GBF-DST  vs  LLM-as-judge

For each comparison, reports:
    - Point accuracy vs human_verdict
    - 95% paired bootstrap CI on the accuracy difference
    - Approximate two-sided p-value
    - Per-class precision / recall / F1 (AVeriTeC Table 4 style)
    - Macro-F1

The H-GBF-DST CSV uses the column schema from run_hgbf_dst.py:
    claim_id, with_kg_verdict, human_verdict, answer_verdict,
    with_kg_vs_human_is_correct, without_kg_verdict

The Vanilla-LLM and LLM-as-judge CSVs use the same schema (either from
make_no_kg_baseline_csv.py or from the standard kg_comparison_verifier
output), so the same loader works for all three.

Usage:
    python3 bootstrap_ci_hgbf.py \\
        --hgbf-csv      results/graphical_GBF-DST/answer_thr060_4axis/kg_comparison_result_answer_hgbf_dst_20260716_192256.csv \\
        --vanilla-csv   results/scores_averitec_thr060/answer_vanilla_llm/kg_comparison_result_answer_no_kg_20260716_141711.csv \\
        --llm-judge-csv results/scores_averitec_thr060/answer_llm_direct/kg_comparison_result_answer_llm_direct_<ts>.csv \\
        --mode          answer \\
        --output-dir    results/graphical_GBF-DST/bootstrap_ci_hgbf/answer \\
        --n-resamples   2000 \\
        --seed          42

    # docs fold (same flags, swap --mode docs and paths)
    python3 bootstrap_ci_hgbf.py \\
        --hgbf-csv      results/graphical_GBF-DST/docs_thr060_4axis/kg_comparison_result_docs_hgbf_dst_<ts>.csv \\
        --vanilla-csv   results/scores_averitec_thr060/docs_vanilla_llm/kg_comparison_result_docs_no_kg_<ts>.csv \\
        --llm-judge-csv results/scores_averitec_thr060/docs_llm_direct/kg_comparison_result_docs_llm_direct_<ts>.csv \\
        --mode          docs \\
        --output-dir    results/graphical_GBF-DST/bootstrap_ci_hgbf/docs

Outputs (in --output-dir):
    bootstrap_ci_hgbf_<mode>_<ts>.csv   — machine-readable summary
    bootstrap_ci_hgbf_<mode>_<ts>.txt   — human-readable report
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
VERDICT_CLASSES = ["CONFIRMED", "REJECTED", NEI]
VERDICT_SHORT = {
    "CONFIRMED": "CONF",
    "REJECTED":  "REJ",
    NEI:         "NEI",
}
TRUE_STR = {"true", "1", "yes", "t"}


# ---------------------------------------------------------------------------
# Loaders — handle both the rich kg_comparison_verifier schema and the slim
# run_hgbf_dst schema (which only has with_kg_vs_human_is_correct, not
# with_kg_vs_answer_is_correct).
# ---------------------------------------------------------------------------
def _to_bool(value) -> Optional[bool]:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s == "":
        return None
    if s in TRUE_STR:
        return True
    return False


def load_verdicts(csv_path: str) -> Dict[str, Dict]:
    """
    Read a kg_comparison_result_*.csv and return per-claim dict:
        {
          "predicted":      str   (with_kg_verdict),
          "human_verdict":  str   (if present),
          "answer_verdict": str   (if present),
          "vs_human":       bool  (if column present, else derived from predicted==human_verdict),
          "vs_answer":      bool  (if column present, else derived from predicted==answer_verdict),
        }
    Works with both the full kg_comparison_verifier schema and the slim
    run_hgbf_dst schema.
    """
    out: Dict[str, Dict] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            cid = row.get("claim_id", "").strip()
            if not cid:
                continue
            pred = row.get("with_kg_verdict", "").strip()
            if pred == "ERROR":
                continue

            entry: Dict = {"predicted": pred}

            hv = row.get("human_verdict", "").strip()
            if hv:
                entry["human_verdict"] = hv

            av = row.get("answer_verdict", "").strip()
            if av:
                entry["answer_verdict"] = av

            # vs_human: prefer explicit column, fall back to string comparison
            vh = _to_bool(row.get("with_kg_vs_human_is_correct"))
            if vh is None and hv and pred:
                vh = (pred == hv)
            if vh is not None:
                entry["vs_human"] = vh

            # vs_answer: prefer explicit column, fall back to string comparison
            va = _to_bool(row.get("with_kg_vs_answer_is_correct"))
            if va is None:
                va = _to_bool(row.get("with_kg_LLM_is_correct"))
            if va is None and av and pred:
                va = (pred == av)
            if va is not None:
                entry["vs_answer"] = va

            out[cid] = entry
    return out


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(
    correct_a: List[bool],
    correct_b: List[bool],
    n_resamples: int,
    ci_pct: float = 95.0,
    seed: Optional[int] = None,
) -> Dict:
    """Paired bootstrap CI on accuracy(a) - accuracy(b)."""
    n = len(correct_a)
    assert n == len(correct_b), "paired arrays must have equal length"
    if n == 0:
        return {
            "n": 0,
            "acc_a_pct": None, "acc_b_pct": None,
            "diff_pct": None, "diff_lo_pct": None, "diff_hi_pct": None,
            "p_value": None,
        }
    rng = random.Random(seed)
    acc_a = sum(correct_a) / n
    acc_b = sum(correct_b) / n
    obs_diff = acc_a - acc_b

    diffs = []
    n_opposite = 0
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = sum(correct_a[i] for i in idx) / n
        sb = sum(correct_b[i] for i in idx) / n
        d = sa - sb
        diffs.append(d)
        if (obs_diff > 0 and d <= 0) or (obs_diff < 0 and d >= 0) or obs_diff == 0:
            n_opposite += 1

    diffs.sort()
    alpha = (100 - ci_pct) / 2 / 100
    lo_idx = max(0, min(int(alpha * n_resamples), n_resamples - 1))
    hi_idx = max(0, min(int((1 - alpha) * n_resamples) - 1, n_resamples - 1))

    return {
        "n": n,
        "acc_a_pct": acc_a * 100,
        "acc_b_pct": acc_b * 100,
        "diff_pct": obs_diff * 100,
        "diff_lo_pct": diffs[lo_idx] * 100,
        "diff_hi_pct": diffs[hi_idx] * 100,
        "p_value": min(2 * n_opposite / n_resamples, 1.0),
    }


# ---------------------------------------------------------------------------
# Per-class F1
# ---------------------------------------------------------------------------
def _f1(p: float, r: float) -> float:
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def per_class_prf(predicted: List[str], reference: List[str]) -> Dict:
    out: Dict = {}
    f1s = []
    for cls in VERDICT_CLASSES:
        tp = sum(1 for p, r in zip(predicted, reference) if p == cls and r == cls)
        fp = sum(1 for p, r in zip(predicted, reference) if p == cls and r != cls)
        fn = sum(1 for p, r in zip(predicted, reference) if p != cls and r == cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f    = _f1(prec, rec)
        out[cls] = {"precision": prec, "recall": rec, "f1": f, "support": tp + fn}
        f1s.append(f)
    out["_macro"] = {"f1": sum(f1s) / len(f1s) if f1s else 0.0}
    return out


# ---------------------------------------------------------------------------
# Compare one pair of methods
# ---------------------------------------------------------------------------
def compare_pair(
    data_a: Dict[str, Dict],
    data_b: Dict[str, Dict],
    label_a: str,
    label_b: str,
    reference: str,          # "vs_human" or "vs_answer"
    n_resamples: int,
    seed: Optional[int],
) -> Dict:
    """
    Returns one result dict for the given reference (vs_human or vs_answer).
    """
    ref_col = "human_verdict" if reference == "vs_human" else "answer_verdict"
    shared = sorted(set(data_a.keys()) & set(data_b.keys()))

    # Claims where both have the correctness boolean for this reference
    usable = [cid for cid in shared
              if reference in data_a[cid] and reference in data_b[cid]]

    ca = [data_a[cid][reference] for cid in usable]
    cb = [data_b[cid][reference] for cid in usable]
    ci = paired_bootstrap_ci(ca, cb, n_resamples=n_resamples, seed=seed)

    result: Dict = {
        "label_a": label_a,
        "label_b": label_b,
        "reference": reference,
        **ci,
    }

    # Per-class F1 — claims where both have the reference verdict string
    with_ref = [cid for cid in usable
                if data_a[cid].get(ref_col) and data_b[cid].get(ref_col)]
    if with_ref:
        preds_a = [data_a[cid]["predicted"] for cid in with_ref]
        preds_b = [data_b[cid]["predicted"] for cid in with_ref]
        refs    = [data_a[cid][ref_col]     for cid in with_ref]
        result["n_with_ref"] = len(with_ref)
        result["prf_a"] = per_class_prf(preds_a, refs)
        result["prf_b"] = per_class_prf(preds_b, refs)
    else:
        result["n_with_ref"] = 0
        result["prf_a"] = None
        result["prf_b"] = None

    return result


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def _prf_block(prf: Optional[Dict], label: str) -> List[str]:
    if not prf:
        return [f"    {label}:  no reference verdict available"]
    lines = [f"    {label}:"]
    for cls, short in VERDICT_SHORT.items():
        s = prf.get(cls, {})
        lines.append(
            f"      {short:>4}   P={s.get('precision',0)*100:6.2f}%   "
            f"R={s.get('recall',0)*100:6.2f}%   "
            f"F1={s.get('f1',0)*100:6.2f}%   "
            f"(support={s.get('support',0)})"
        )
    macro = prf.get("_macro", {}).get("f1", 0.0) * 100
    lines.append(f"      macro-F1 = {macro:.2f}%")
    return lines


def write_report(results: List[Dict], output_dir: str, mode: str,
                 timestamp: str, n_resamples: int) -> str:
    lines = [
        f"PAIRED BOOTSTRAP CI — LLM-H-GBF-DST-4axis vs baselines   [mode={mode}]",
        "=" * 70,
        f"Generated: {timestamp}",
        f"Resamples: {n_resamples}",
        "",
        "Comparisons:",
        "  A = LLM-H-GBF-DST-4axis",
        "  B = Vanilla-LLM (no KG)  OR  LLM-as-judge",
        "",
    ]
    for r in results:
        lines.append(f"--- {r['label_a']}  vs  {r['label_b']}   ({r['reference']}) ---")
        lines.append(f"  n paired claims: {r['n']}")
        if r["acc_a_pct"] is None:
            lines.append("  no comparable rows found")
            lines.append("")
            continue
        lines.append(f"  Accuracy A ({r['label_a']}):  {r['acc_a_pct']:.2f}%")
        lines.append(f"  Accuracy B ({r['label_b']}):  {r['acc_b_pct']:.2f}%")
        lines.append(
            f"  Diff (A - B): {r['diff_pct']:+.2f} pp   "
            f"95% CI: [{r['diff_lo_pct']:+.2f}, {r['diff_hi_pct']:+.2f}]   "
            f"p ≈ {r['p_value']:.3f}"
        )
        sig = (r["diff_lo_pct"] > 0) or (r["diff_hi_pct"] < 0)
        lines.append("  Statistically significant at 95%: " + ("YES ✓" if sig else "no"))
        n_ref = r.get("n_with_ref", 0)
        if n_ref > 0:
            lines.append(f"  Per-class P/R/F1  (n with reference verdict = {n_ref}):")
            lines.extend(_prf_block(r.get("prf_a"), r["label_a"]))
            lines.extend(_prf_block(r.get("prf_b"), r["label_b"]))
        else:
            lines.append("  (per-class F1 unavailable — reference verdict column missing)")
        lines.append("")

    path = os.path.join(output_dir, f"bootstrap_ci_hgbf_{mode}_{timestamp}.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    return path


def write_csv(results: List[Dict], output_dir: str, mode: str, timestamp: str) -> str:
    cls_shorts = list(VERDICT_SHORT.values())
    prf_cols = []
    for label in ("a", "b"):
        for short in cls_shorts:
            prf_cols += [f"{short}_p_{label}", f"{short}_r_{label}",
                         f"{short}_f1_{label}", f"{short}_sup_{label}"]
        prf_cols.append(f"macroF1_{label}")

    fieldnames = (
        ["label_a", "label_b", "reference", "mode",
         "n", "n_with_ref",
         "acc_a_pct", "acc_b_pct",
         "diff_pct", "diff_lo_pct", "diff_hi_pct", "p_value"]
        + prf_cols
    )

    def _flat_prf(prf: Optional[Dict], label: str) -> Dict:
        out: Dict = {}
        for cls, short in VERDICT_SHORT.items():
            s = (prf or {}).get(cls, {})
            out[f"{short}_p_{label}"]   = s.get("precision")
            out[f"{short}_r_{label}"]   = s.get("recall")
            out[f"{short}_f1_{label}"]  = s.get("f1")
            out[f"{short}_sup_{label}"] = s.get("support")
        out[f"macroF1_{label}"] = (prf or {}).get("_macro", {}).get("f1")
        return out

    path = os.path.join(output_dir, f"bootstrap_ci_hgbf_{mode}_{timestamp}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            row = {k: r.get(k) for k in fieldnames}
            row["mode"] = mode
            row.update(_flat_prf(r.get("prf_a"), "a"))
            row.update(_flat_prf(r.get("prf_b"), "b"))
            w.writerow(row)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Paired bootstrap CI: LLM-H-GBF-DST-4axis vs Vanilla-LLM and LLM-as-judge"
    )
    parser.add_argument("--hgbf-csv",      type=str, required=True,
                        help="H-GBF-DST result CSV (from run_hgbf_dst.py)")
    parser.add_argument("--vanilla-csv",   type=str, required=True,
                        help="Vanilla-LLM result CSV (from make_no_kg_baseline_csv.py)")
    parser.add_argument("--llm-judge-csv", type=str, required=True,
                        help="LLM-as-judge result CSV (from run_kg_comparison_*.py --fusion llm_direct)")
    parser.add_argument("--mode",          type=str, required=True,
                        choices=["answer", "docs", "gold"],
                        help="Dataset fold (answer / docs / gold)")
    parser.add_argument("--output-dir",    type=str, required=True)
    parser.add_argument("--n-resamples",   type=int, default=2000)
    parser.add_argument("--seed",          type=int, default=42)
    parser.add_argument("--reference",     type=str, default="vs_human",
                        choices=["vs_human", "vs_answer", "both"],
                        help="Which reference to evaluate against (default: vs_human)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"[bootstrap_ci_hgbf] loading CSVs ...", file=sys.stderr)
    hgbf    = load_verdicts(args.hgbf_csv)
    vanilla = load_verdicts(args.vanilla_csv)
    judge   = load_verdicts(args.llm_judge_csv)
    print(f"  H-GBF-DST:    {len(hgbf)} claims", file=sys.stderr)
    print(f"  Vanilla-LLM:  {len(vanilla)} claims", file=sys.stderr)
    print(f"  LLM-as-judge: {len(judge)} claims", file=sys.stderr)

    references = (
        ["vs_human", "vs_answer"] if args.reference == "both"
        else [args.reference]
    )

    results: List[Dict] = []
    for ref in references:
        results.append(compare_pair(
            hgbf, vanilla,
            label_a="H-GBF-DST-4axis",
            label_b="Vanilla-LLM",
            reference=ref,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ))
        results.append(compare_pair(
            hgbf, judge,
            label_a="H-GBF-DST-4axis",
            label_b="LLM-as-judge",
            reference=ref,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ))

    csv_path = write_csv(results, args.output_dir, args.mode, timestamp)
    txt_path = write_report(results, args.output_dir, args.mode, timestamp, args.n_resamples)
    print(f"\nBootstrap CI CSV:    {csv_path}")
    print(f"Bootstrap CI report: {txt_path}")


if __name__ == "__main__":
    main()
