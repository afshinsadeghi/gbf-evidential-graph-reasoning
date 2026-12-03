#!/usr/bin/env python3
"""
sweep_retrieval_quality.py
--------------------------

AVeriTeC-Table-3-style retrieval-quality sweep. For a given set of method-pairs
and a set of retrieval-quality thresholds λ, runs the paired bootstrap comparison
at each λ and produces one compact summary of how each pairwise CI, per-class
F1, and macro-F1 evolves as retrieval quality is required to be stricter.

Retrieval quality per claim is defined as:

    q(claim) = max over retrieved triples of  ( |E_t| / 2 ) * W_t

which is the maximum single-triple mass that any GBF variant would put on
{C} or {R} before combination. A claim with q = 0 means every retrieved
triple was scored neutral (E = 0) or zero-weight (W = 0) — literally
irrelevant evidence — and is dropped at any λ > 0. This mirrors
AVeriTeC's convention of conditioning accuracy on Hungarian-METEOR ≥ λ,
except that we use the GBF scoring framework's own signal instead of a
gold-evidence match.

Usage:
    python3 sweep_retrieval_quality.py \
        --pairs pairs.txt \
        --scores-file results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --output-dir results/scores_averitec_baseline/retrieval_quality_sweep \
        --lambdas 0.0,0.10,0.20,0.35 \
        --n-resamples 1000

Output:
    <output-dir>/sweep_summary_<timestamp>.csv   — flat table, one row per (pair, reference, λ)
    <output-dir>/sweep_summary_<timestamp>.txt   — human-readable table, one section per (pair, reference)
"""
import argparse
import csv
import os
from datetime import datetime
from typing import Dict, List

from bootstrap_ci import (
    compare_pair,
    load_retrieval_quality_from_scored_triples,
    read_pairs_file,
    VERDICT_SHORT,
)


def parse_lambdas(spec: str) -> List[float]:
    return [float(x.strip()) for x in spec.split(",") if x.strip()]


def build_summary_rows(
    pairs: List,
    retrieval_quality: Dict[str, float],
    lambdas: List[float],
    n_resamples: int,
    seed: int,
) -> List[Dict]:
    """
    Returns a flat list of summary rows, one per (pair, reference, λ). Each row
    carries the same fields the underlying compare_pair produces so the summary
    CSV can be joined directly with the per-run bootstrap_ci CSVs if needed.
    """
    rows: List[Dict] = []
    for label_a, file_a, label_b, file_b in pairs:
        for lam in lambdas:
            per_pair_rows = compare_pair(
                file_a=file_a, file_b=file_b,
                label_a=label_a, label_b=label_b,
                n_resamples=n_resamples,
                seed=seed,
                retrieval_quality=retrieval_quality,
                min_retrieval_quality=lam,
            )
            for r in per_pair_rows:
                summary = {
                    "label_a": r["label_a"],
                    "label_b": r["label_b"],
                    "reference": r["reference"],
                    "lambda": lam,
                    "n_before_filter": r.get("n_before_retrieval_filter"),
                    "n_dropped": r.get("n_dropped_by_retrieval"),
                    "n_after_filter": r.get("n"),
                    "acc_a_pct": r.get("acc_a_pct"),
                    "acc_b_pct": r.get("acc_b_pct"),
                    "diff_pct": r.get("diff_pct"),
                    "diff_lo_pct": r.get("diff_lo_pct"),
                    "diff_hi_pct": r.get("diff_hi_pct"),
                    "p_value": r.get("p_value"),
                    "macroF1_a": (r.get("prf_a") or {}).get("_macro", {}).get("f1"),
                    "macroF1_b": (r.get("prf_b") or {}).get("_macro", {}).get("f1"),
                }
                # Flatten per-class F1 for both methods into short-name columns
                for cls, short in VERDICT_SHORT.items():
                    for who, prf in (("a", r.get("prf_a")), ("b", r.get("prf_b"))):
                        summary[f"{short}_f1_{who}"] = (prf or {}).get(cls, {}).get("f1")
                rows.append(summary)
    return rows


def write_csv(rows: List[Dict], output_dir: str, timestamp: str) -> str:
    path = os.path.join(output_dir, f"sweep_summary_{timestamp}.csv")
    # Preserve column order for AVeriTeC-style readability
    fixed = [
        "label_a", "label_b", "reference", "lambda",
        "n_before_filter", "n_dropped", "n_after_filter",
        "acc_a_pct", "acc_b_pct",
        "diff_pct", "diff_lo_pct", "diff_hi_pct", "p_value",
        "macroF1_a", "macroF1_b",
    ]
    prf_cols = []
    for cls, short in VERDICT_SHORT.items():
        prf_cols += [f"{short}_f1_a", f"{short}_f1_b"]
    fieldnames = fixed + prf_cols
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})
    return path


def _fmt(v, spec=".2f"):
    return format(v, spec) if v is not None else "N/A"


def write_report(rows: List[Dict], output_dir: str, timestamp: str) -> str:
    """
    One section per (pair, reference); one line per λ inside it. Layout mirrors
    the AVeriTeC Table 3 style: rows are methods (implicitly, via the pair),
    columns are increasing retrieval-quality thresholds.
    """
    # Group rows by (label_a, label_b, reference)
    grouped: Dict = {}
    for r in rows:
        key = (r["label_a"], r["label_b"], r["reference"])
        grouped.setdefault(key, []).append(r)

    lines = [
        "RETRIEVAL-QUALITY SWEEP — AVeriTeC Table-3 style",
        "================================================",
        f"Generated: {timestamp}",
        f"Per-claim retrieval quality: q(claim) = max_t (|E|/2) * W",
        f"Higher λ = only claims where at least one retrieved triple contributed",
        f"          ≥ λ mass are counted (rest are 'retrieval-failed').",
        "",
    ]
    for (la, lb, ref), sec_rows in grouped.items():
        lines.append(f"--- {la}  vs  {lb}   (reference: {ref}) ---")
        header = (
            f"    {'λ':>6}   "
            f"{'n_kept':>7}   {'n_drop':>7}   "
            f"{'acc_A':>7}   {'acc_B':>7}   "
            f"{'Δpp':>7}   {'CI_lo':>7}   {'CI_hi':>7}   "
            f"{'p':>6}   "
            f"{'macF1_A':>7}   {'macF1_B':>7}"
        )
        lines.append(header)
        lines.append("    " + "-" * (len(header) - 4))
        # Sort by λ so the sweep reads left→right, low→high threshold
        for r in sorted(sec_rows, key=lambda x: x["lambda"]):
            lines.append(
                f"    {r['lambda']:>6.2f}   "
                f"{r['n_after_filter']:>7}   {r['n_dropped']:>7}   "
                f"{_fmt(r['acc_a_pct'], '6.2f'):>7}   {_fmt(r['acc_b_pct'], '6.2f'):>7}   "
                f"{_fmt(r['diff_pct'], '+6.2f'):>7}   "
                f"{_fmt(r['diff_lo_pct'], '+6.2f'):>7}   {_fmt(r['diff_hi_pct'], '+6.2f'):>7}   "
                f"{_fmt(r['p_value'], '5.3f'):>6}   "
                f"{_fmt((r['macroF1_a'] or 0) * 100 if r['macroF1_a'] is not None else None, '6.2f'):>7}   "
                f"{_fmt((r['macroF1_b'] or 0) * 100 if r['macroF1_b'] is not None else None, '6.2f'):>7}"
            )
        lines.append("")

    path = os.path.join(output_dir, f"sweep_summary_{timestamp}.txt")
    with open(path, 'w') as f:
        f.write("\n".join(lines))
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Sweep the retrieval-quality λ threshold across paired bootstrap comparisons"
    )
    parser.add_argument("--pairs", type=str, required=True,
                        help="Pairs file (tab- or comma-separated: label_a, file_a, label_b, file_b)")
    parser.add_argument("--scores-file", type=str, required=True,
                        help="scored_triples_<mode>.csv used to compute per-claim retrieval quality")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--lambdas", type=str, default="0.0,0.10,0.20,0.35",
                        help='Comma-separated list of λ values, e.g. "0.0,0.10,0.20,0.35"')
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = read_pairs_file(args.pairs)
    if not pairs:
        parser.error(f"No pairs read from {args.pairs}")

    lambdas = parse_lambdas(args.lambdas)
    if not lambdas:
        parser.error(f"No lambdas parsed from {args.lambdas!r}")

    retrieval_quality = load_retrieval_quality_from_scored_triples(args.scores_file)
    print(f"Loaded retrieval quality for {len(retrieval_quality)} claims "
          f"(claims not in this dict get q = 0 by default and drop out at any λ > 0)")
    print(f"Sweeping λ ∈ {lambdas} over {len(pairs)} pair(s)")

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    rows = build_summary_rows(pairs, retrieval_quality, lambdas, args.n_resamples, args.seed)
    csv_path = write_csv(rows, args.output_dir, timestamp)
    txt_path = write_report(rows, args.output_dir, timestamp)
    print(f"Sweep CSV:    {csv_path}")
    print(f"Sweep report: {txt_path}")


if __name__ == "__main__":
    main()
