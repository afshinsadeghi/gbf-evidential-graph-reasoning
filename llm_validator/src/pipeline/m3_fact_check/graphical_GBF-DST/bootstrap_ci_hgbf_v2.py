#!/usr/bin/env python3
"""
bootstrap_ci_hgbf_v2.py
-----------------------
Version 2 of bootstrap_ci_hgbf.py.

CHANGES vs v1 (2026-09-20):
  * Adds a paired bootstrap CI on **macro-F1** in addition to accuracy.
  * Both statistics are computed from the SAME resampled indices, so the
    two CIs are jointly interpretable and the accuracy / macro-F1 comparisons
    reference identical claim draws.
  * Report now shows one comparison block per (method-pair × reference)
    with two lines: `Δ Acc` and `Δ macro-F1`, each with its own 95% CI
    and two-sided p-value.
  * The v1 file is preserved unchanged for tracking (its numbers were used
    for the 2026-07-17 audit; v2 supersedes it for camera-ready reporting).

Reads three kg_comparison_result_*.csv files (unchanged from v1):
    --hgbf-csv      : H-GBF-DST result (from run_hgbf_dst.py)
    --vanilla-csv   : Vanilla-LLM result (from make_no_kg_baseline_csv.py)
    --llm-judge-csv : LLM-as-judge result (from run_kg_comparison_*.py --fusion llm_direct)

Modes supported: answer, docs, gold, pubhealth (v2 adds pubhealth).

Outputs (in --output-dir):
    bootstrap_ci_hgbf_v2_<mode>_<ts>.csv   — machine-readable summary
    bootstrap_ci_hgbf_v2_<mode>_<ts>.txt   — human-readable report

Usage:
    python3 bootstrap_ci_hgbf_v2.py \\
        --hgbf-csv      <path> \\
        --vanilla-csv   <path> \\
        --llm-judge-csv <path> \\
        --mode          {answer,docs,gold,pubhealth} \\
        --output-dir    evaluation_scripts/bootstrap_ci_20260920 \\
        --n-resamples   2000 \\
        --seed          42 \\
        --reference     vs_human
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
# Loaders (unchanged from v1)
# ---------------------------------------------------------------------------
def _to_bool(value) -> Optional[bool]:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s == "":
        return None
    return s in TRUE_STR


def _norm_verdict(v: str) -> str:
    """Normalise verdict strings to the canonical three classes."""
    if not v:
        return ""
    u = v.strip().upper()
    if "CONFIRMED" in u and "REJECTED" not in u:
        return "CONFIRMED"
    if "REJECTED" in u and "CONFIRMED" not in u:
        return "REJECTED"
    if any(k in u for k in ("INSUFFICIENT", "CONFLICTING", "NEI",
                            "NOT ENOUGH", "MIXTURE", "UNPROVEN")):
        return NEI
    return v.strip()


def load_verdicts(csv_path: str) -> Dict[str, Dict]:
    """Read a kg_comparison_result_*.csv and return per-claim dict."""
    out: Dict[str, Dict] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            cid = row.get("claim_id", "").strip()
            if not cid:
                continue
            pred_raw = row.get("with_kg_verdict", "").strip()
            if pred_raw == "ERROR" or not pred_raw:
                continue

            entry: Dict = {"predicted": _norm_verdict(pred_raw)}

            hv = row.get("human_verdict", "").strip()
            if hv:
                entry["human_verdict"] = _norm_verdict(hv)

            av = row.get("answer_verdict", "").strip()
            if av:
                entry["answer_verdict"] = _norm_verdict(av)

            vh = _to_bool(row.get("with_kg_vs_human_is_correct"))
            if vh is None and hv and pred_raw:
                vh = (entry["predicted"] == entry.get("human_verdict"))
            if vh is not None:
                entry["vs_human"] = vh

            va = _to_bool(row.get("with_kg_vs_answer_is_correct"))
            if va is None:
                va = _to_bool(row.get("with_kg_LLM_is_correct"))
            if va is None and av and pred_raw:
                va = (entry["predicted"] == entry.get("answer_verdict"))
            if va is not None:
                entry["vs_answer"] = va

            out[cid] = entry
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _macro_f1(preds: List[str], refs: List[str]) -> float:
    """Macro-F1 over the three canonical verdict classes."""
    if not preds or len(preds) != len(refs):
        return 0.0
    f1s = []
    for cls in VERDICT_CLASSES:
        tp = sum(1 for p, r in zip(preds, refs) if p == cls and r == cls)
        fp = sum(1 for p, r in zip(preds, refs) if p == cls and r != cls)
        fn = sum(1 for p, r in zip(preds, refs) if p != cls and r == cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec))
    return sum(f1s) / len(f1s)


def per_class_prf(preds: List[str], refs: List[str]) -> Dict:
    out: Dict = {}
    f1s = []
    for cls in VERDICT_CLASSES:
        tp = sum(1 for p, r in zip(preds, refs) if p == cls and r == cls)
        fp = sum(1 for p, r in zip(preds, refs) if p == cls and r != cls)
        fn = sum(1 for p, r in zip(preds, refs) if p != cls and r == cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f    = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
        out[cls] = {"precision": prec, "recall": rec, "f1": f, "support": tp + fn}
        f1s.append(f)
    out["_macro"] = {"f1": sum(f1s) / len(f1s) if f1s else 0.0}
    return out


# ---------------------------------------------------------------------------
# Joint paired bootstrap on accuracy AND macro-F1
# ---------------------------------------------------------------------------
def paired_bootstrap_joint(
    preds_a: List[str],
    preds_b: List[str],
    refs:    List[str],
    n_resamples: int,
    ci_pct: float = 95.0,
    seed: Optional[int] = None,
) -> Dict:
    """
    Paired bootstrap over the SAME resampled indices for both statistics.
    Returns point + CI + p-value for both accuracy and macro-F1 deltas.

    All three lists must have identical length and correspond claim-by-claim.
    """
    n = len(refs)
    if not (len(preds_a) == len(preds_b) == n) or n == 0:
        return {"n": 0}

    correct_a = [preds_a[i] == refs[i] for i in range(n)]
    correct_b = [preds_b[i] == refs[i] for i in range(n)]

    acc_a = sum(correct_a) / n
    acc_b = sum(correct_b) / n
    obs_diff_acc = acc_a - acc_b

    mf1_a = _macro_f1(preds_a, refs)
    mf1_b = _macro_f1(preds_b, refs)
    obs_diff_mf1 = mf1_a - mf1_b

    rng = random.Random(seed)
    diffs_acc: List[float] = []
    diffs_mf1: List[float] = []
    n_opp_acc = 0
    n_opp_mf1 = 0

    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        # Accuracy on the same resample
        sa_acc = sum(correct_a[i] for i in idx) / n
        sb_acc = sum(correct_b[i] for i in idx) / n
        d_acc = sa_acc - sb_acc
        diffs_acc.append(d_acc)
        if (obs_diff_acc > 0 and d_acc <= 0) \
           or (obs_diff_acc < 0 and d_acc >= 0) \
           or obs_diff_acc == 0:
            n_opp_acc += 1

        # Macro-F1 on the same resample
        rs_preds_a = [preds_a[i] for i in idx]
        rs_preds_b = [preds_b[i] for i in idx]
        rs_refs    = [refs[i]    for i in idx]
        sa_mf1 = _macro_f1(rs_preds_a, rs_refs)
        sb_mf1 = _macro_f1(rs_preds_b, rs_refs)
        d_mf1 = sa_mf1 - sb_mf1
        diffs_mf1.append(d_mf1)
        if (obs_diff_mf1 > 0 and d_mf1 <= 0) \
           or (obs_diff_mf1 < 0 and d_mf1 >= 0) \
           or obs_diff_mf1 == 0:
            n_opp_mf1 += 1

    diffs_acc.sort()
    diffs_mf1.sort()
    alpha = (100 - ci_pct) / 2 / 100
    lo_idx = max(0, min(int(alpha * n_resamples), n_resamples - 1))
    hi_idx = max(0, min(int((1 - alpha) * n_resamples) - 1, n_resamples - 1))

    return {
        "n": n,
        "acc_a_pct": acc_a * 100,
        "acc_b_pct": acc_b * 100,
        "acc_diff_pct": obs_diff_acc * 100,
        "acc_lo_pct":   diffs_acc[lo_idx] * 100,
        "acc_hi_pct":   diffs_acc[hi_idx] * 100,
        "acc_p_value":  min(2 * n_opp_acc / n_resamples, 1.0),

        "mf1_a_pct": mf1_a * 100,
        "mf1_b_pct": mf1_b * 100,
        "mf1_diff_pct": obs_diff_mf1 * 100,
        "mf1_lo_pct":   diffs_mf1[lo_idx] * 100,
        "mf1_hi_pct":   diffs_mf1[hi_idx] * 100,
        "mf1_p_value":  min(2 * n_opp_mf1 / n_resamples, 1.0),
    }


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
    ref_col = "human_verdict" if reference == "vs_human" else "answer_verdict"
    shared = sorted(set(data_a.keys()) & set(data_b.keys()))

    # Restrict to claims where BOTH sides have a normalised predicted string
    # AND the reference verdict is present in both. This is stricter than v1
    # (which allowed accuracy-only pairs) but is required for the joint stats
    # to be paired.
    usable = [cid for cid in shared
              if data_a[cid].get("predicted")
              and data_b[cid].get("predicted")
              and data_a[cid].get(ref_col)
              and data_b[cid].get(ref_col)]

    preds_a = [data_a[cid]["predicted"] for cid in usable]
    preds_b = [data_b[cid]["predicted"] for cid in usable]
    refs    = [data_a[cid][ref_col]     for cid in usable]

    stats = paired_bootstrap_joint(preds_a, preds_b, refs,
                                   n_resamples=n_resamples, seed=seed)

    result: Dict = {
        "label_a": label_a,
        "label_b": label_b,
        "reference": reference,
        **stats,
    }
    if usable:
        result["prf_a"] = per_class_prf(preds_a, refs)
        result["prf_b"] = per_class_prf(preds_b, refs)
    else:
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


def _sig(lo: float, hi: float) -> str:
    return "YES ✓" if (lo > 0 or hi < 0) else "no"


def write_report(results: List[Dict], output_dir: str, mode: str,
                 timestamp: str, n_resamples: int) -> str:
    lines = [
        f"PAIRED BOOTSTRAP CI — H-GBF-DST vs baselines   [mode={mode}]   [v2: acc + macro-F1]",
        "=" * 90,
        f"Generated: {timestamp}",
        f"Resamples: {n_resamples}",
        "",
        "Comparisons:",
        "  A = H-GBF-DST",
        "  B = Vanilla-LLM (no KG)  OR  LLM-as-judge",
        "",
        "Both statistics are computed from the SAME resampled indices per iteration,",
        "so accuracy and macro-F1 deltas are jointly paired on identical claim draws.",
        "",
    ]
    for r in results:
        lines.append(f"--- {r['label_a']}  vs  {r['label_b']}   ({r['reference']}) ---")
        lines.append(f"  n paired claims: {r.get('n', 0)}")
        if r.get("n", 0) == 0:
            lines.append("  no comparable rows found")
            lines.append("")
            continue

        # Accuracy line
        lines.append(
            f"  Accuracy   A: {r['acc_a_pct']:6.2f}%   "
            f"B: {r['acc_b_pct']:6.2f}%   "
            f"Δ = {r['acc_diff_pct']:+.2f} pp   "
            f"95% CI: [{r['acc_lo_pct']:+.2f}, {r['acc_hi_pct']:+.2f}]   "
            f"p ≈ {r['acc_p_value']:.3f}   "
            f"sig: {_sig(r['acc_lo_pct'], r['acc_hi_pct'])}"
        )
        # Macro-F1 line
        lines.append(
            f"  Macro-F1   A: {r['mf1_a_pct']:6.2f}%   "
            f"B: {r['mf1_b_pct']:6.2f}%   "
            f"Δ = {r['mf1_diff_pct']:+.2f} pp   "
            f"95% CI: [{r['mf1_lo_pct']:+.2f}, {r['mf1_hi_pct']:+.2f}]   "
            f"p ≈ {r['mf1_p_value']:.3f}   "
            f"sig: {_sig(r['mf1_lo_pct'], r['mf1_hi_pct'])}"
        )

        if r.get("prf_a") and r.get("prf_b"):
            lines.append(f"  Per-class P/R/F1:")
            lines.extend(_prf_block(r["prf_a"], r["label_a"]))
            lines.extend(_prf_block(r["prf_b"], r["label_b"]))
        lines.append("")

    path = os.path.join(output_dir, f"bootstrap_ci_hgbf_v2_{mode}_{timestamp}.txt")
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
        ["label_a", "label_b", "reference", "mode", "n",
         "acc_a_pct", "acc_b_pct",
         "acc_diff_pct", "acc_lo_pct", "acc_hi_pct", "acc_p_value",
         "mf1_a_pct", "mf1_b_pct",
         "mf1_diff_pct", "mf1_lo_pct", "mf1_hi_pct", "mf1_p_value"]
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

    path = os.path.join(output_dir, f"bootstrap_ci_hgbf_v2_{mode}_{timestamp}.csv")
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
        description="Paired bootstrap CI (v2) on accuracy AND macro-F1: "
                    "H-GBF-DST vs Vanilla-LLM and LLM-as-judge"
    )
    parser.add_argument("--hgbf-csv",      type=str, required=True,
                        help="H-GBF-DST result CSV (from run_hgbf_dst.py)")
    parser.add_argument("--vanilla-csv",   type=str, required=True,
                        help="Vanilla-LLM result CSV (from make_no_kg_baseline_csv.py)")
    parser.add_argument("--llm-judge-csv", type=str, required=True,
                        help="LLM-as-judge result CSV (from run_kg_comparison_*.py --fusion llm_direct)")
    parser.add_argument("--mode",          type=str, required=True,
                        choices=["answer", "docs", "gold", "pubhealth"],
                        help="Dataset fold (answer / docs / gold / pubhealth)")
    parser.add_argument("--output-dir",    type=str, required=True)
    parser.add_argument("--n-resamples",   type=int, default=2000)
    parser.add_argument("--seed",          type=int, default=42)
    parser.add_argument("--reference",     type=str, default="vs_human",
                        choices=["vs_human", "vs_answer", "both"],
                        help="Which reference to evaluate against (default: vs_human)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"[bootstrap_ci_hgbf_v2] loading CSVs ...", file=sys.stderr)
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
            label_a="H-GBF-DST",
            label_b="Vanilla-LLM",
            reference=ref,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ))
        results.append(compare_pair(
            hgbf, judge,
            label_a="H-GBF-DST",
            label_b="LLM-as-judge",
            reference=ref,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ))

    csv_path = write_csv(results, args.output_dir, args.mode, timestamp)
    txt_path = write_report(results, args.output_dir, args.mode, timestamp, args.n_resamples)
    print(f"\nBootstrap CI CSV (v2):    {csv_path}")
    print(f"Bootstrap CI report (v2): {txt_path}")


if __name__ == "__main__":
    main()
