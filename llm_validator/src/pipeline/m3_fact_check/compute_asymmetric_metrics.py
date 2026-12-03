#!/usr/bin/env python3
"""
compute_asymmetric_metrics.py
==============================

Compute Vanilla, H-Hybrid, and Asymmetric-Hybrid metrics from any
kg_comparison_result_*_hgbf_dst_*.csv (or any csv with the columns
`with_kg_verdict`, `without_kg_verdict`, `human_verdict`).

Emits:
    * A tidy CSV of per-system metrics per input file (long form).
    * A per-claim CSV per input file with the computed asymmetric verdict
      column added, so downstream bootstrap CI / paired analysis can consume
      the same materialized predictions.

Usage
-----

    # Single file, both outputs written next to input
    python compute_asymmetric_metrics.py --input path/to/kg_comparison_result_gold_hgbf_dst_20260716_225758.csv

    # Multiple files, all metrics aggregated into one summary CSV
    python compute_asymmetric_metrics.py \\
        --input results/graphical_GBF-DST/gold_sweep/gamma1.0_disc_on/kg_comparison_result_gold_hgbf_dst_20260716_225758.csv \\
        --input results/graphical_GBF-DST/answer_sweep/gamma1.0_disc_on/kg_comparison_result_answer_hgbf_dst_20260716_225008.csv \\
        --input results/graphical_GBF-DST/lamma_answer_thr060_4axis/kg_comparison_result_answer_hgbf_dst_20260719_181834.csv \\
        --output-summary /tmp/asymmetric_metrics_summary.csv \\
        --output-per-claim-dir /tmp/asymmetric_per_claim

    # Glob-scan a directory tree
    python compute_asymmetric_metrics.py \\
        --scan "results/graphical_GBF-DST/**/kg_comparison_result_*_hgbf_dst_*.csv" \\
        --exclude-glob "*hybrid*" \\
        --output-summary /tmp/all_asymmetric_metrics.csv

Design
------

Asymmetric-Hybrid rule (post-hoc):
    if with_kg_verdict == "REJECTED":   verdict = with_kg_verdict
    else:                                verdict = without_kg_verdict

That is: keep fusion's REJECTED commits; route CONFIRMED and NEI commits
through Vanilla-LLM. Reduces fusion's CONF-FP contribution on modes/LLMs
where fusion under-performs Vanilla on CONFIRMED.

H-Hybrid rule (current deployed):
    verdict = with_kg_verdict if with_kg_verdict != NEI else without_kg_verdict

Vanilla-only rule: verdict = without_kg_verdict.

Also emits per-class F1 and confusion counts for CONFIRMED, REJECTED, NEI
(and any additional labels present in the file — the script auto-detects).
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"

REQUIRED_COLS = {"with_kg_verdict", "without_kg_verdict", "human_verdict"}


# --------------------------------------------------------------------------
# Verdict rules
# --------------------------------------------------------------------------

def vanilla_verdict(row: Dict[str, str]) -> str:
    return row.get("without_kg_verdict", "").strip()


def hhybrid_verdict(row: Dict[str, str], nei_label: str = NEI) -> str:
    v = row.get("with_kg_verdict", "").strip()
    if v == nei_label or v == "":
        return row.get("without_kg_verdict", "").strip()
    return v


def asymmetric_verdict(row: Dict[str, str], keep_class: str = "REJECTED") -> str:
    v = row.get("with_kg_verdict", "").strip()
    if v == keep_class:
        return v
    return row.get("without_kg_verdict", "").strip()


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def per_class_f1(pairs: List[Tuple[str, str]], classes: List[str]) -> Dict[str, Dict[str, float]]:
    out = {}
    for cls in classes:
        tp = sum(1 for p, g in pairs if p == cls and g == cls)
        fp = sum(1 for p, g in pairs if p == cls and g != cls)
        fn = sum(1 for p, g in pairs if p != cls and g == cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        out[cls] = {
            "precision": 100 * precision,
            "recall": 100 * recall,
            "f1": 100 * f1,
            "tp": tp, "fp": fp, "fn": fn,
        }
    return out


def score(pairs: List[Tuple[str, str]], classes: List[str]) -> Dict[str, float]:
    n = len(pairs)
    correct = sum(1 for p, g in pairs if p == g)
    acc = 100 * correct / n if n else 0.0
    per = per_class_f1(pairs, classes)
    mF1 = sum(per[c]["f1"] for c in classes) / max(len(classes), 1)
    return {
        "n": n,
        "correct": correct,
        "accuracy": acc,
        "macro_F1": mF1,
        "per_class": per,
    }


def detect_classes(rows: List[Dict[str, str]]) -> List[str]:
    """Auto-detect classes present in the GOLD column only. Preserves canonical order.

    Only gold-present classes are averaged into macro-F1. Prediction-only labels
    like 'ERROR' or 'UNKNOWN' that never appear in gold are excluded — they
    contribute to false-positive counts for real classes (correctly) but should
    not inflate the denominator of macro-F1 averaging.
    """
    seen = set()
    for r in rows:
        v = r.get("human_verdict", "").strip()
        if v:
            seen.add(v)
    order = ["CONFIRMED", "REJECTED", NEI, "SUPPORTS", "REFUTES", "NEI", "NOT_ENOUGH_INFO"]
    canonical = [c for c in order if c in seen]
    extras = sorted(seen - set(canonical))
    return canonical + extras


def detect_nei_label(classes: List[str]) -> str:
    """Prefer the AVeriTeC NEI label if present, else fall back to shorter 'NEI'."""
    for candidate in (NEI, "NEI", "NOT_ENOUGH_INFO"):
        if candidate in classes:
            return candidate
    return NEI


# --------------------------------------------------------------------------
# Per-file processing
# --------------------------------------------------------------------------

def process_file(input_path: str, output_per_claim_dir: str = None,
                 keep_class: str = "REJECTED") -> Dict:
    """Compute metrics on a single CSV and optionally write per-claim outputs."""
    with open(input_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        missing = REQUIRED_COLS - cols
        if missing:
            raise ValueError(f"{input_path}: missing required columns {missing}")
        rows = [r for r in reader if r.get("human_verdict", "").strip()]

    classes = detect_classes(rows)
    nei_label = detect_nei_label(classes)

    # Build (prediction, gold) pairs under each rule
    van_pairs = [(vanilla_verdict(r), r["human_verdict"].strip()) for r in rows]
    hyb_pairs = [(hhybrid_verdict(r, nei_label), r["human_verdict"].strip()) for r in rows]
    asym_pairs = [(asymmetric_verdict(r, keep_class), r["human_verdict"].strip()) for r in rows]

    metrics = {
        "Vanilla":    score(van_pairs, classes),
        "H-Hybrid":   score(hyb_pairs, classes),
        "Asymmetric": score(asym_pairs, classes),
    }

    # Per-claim output CSV
    per_claim_path = None
    if output_per_claim_dir:
        os.makedirs(output_per_claim_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(input_path))[0]
        per_claim_path = os.path.join(output_per_claim_dir, f"{stem}_asymmetric_per_claim.csv")
        with open(per_claim_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "claim_id", "human_verdict", "with_kg_verdict", "without_kg_verdict",
                "vanilla_verdict", "hhybrid_verdict", "asymmetric_verdict",
                "vanilla_correct", "hhybrid_correct", "asymmetric_correct",
            ])
            for r in rows:
                cid = r.get("claim_id", "").strip()
                gold = r["human_verdict"].strip()
                v_v = vanilla_verdict(r)
                v_h = hhybrid_verdict(r, nei_label)
                v_a = asymmetric_verdict(r, keep_class)
                w.writerow([
                    cid, gold, r.get("with_kg_verdict", "").strip(),
                    r.get("without_kg_verdict", "").strip(),
                    v_v, v_h, v_a,
                    int(v_v == gold), int(v_h == gold), int(v_a == gold),
                ])

    return {
        "input_path": input_path,
        "n": len(rows),
        "classes": classes,
        "nei_label": nei_label,
        "keep_class": keep_class,
        "metrics": metrics,
        "per_claim_path": per_claim_path,
    }


# --------------------------------------------------------------------------
# Summary CSV writer
# --------------------------------------------------------------------------

def write_summary_csv(results: List[Dict], output_path: str):
    """Long-format summary: one row per (file, system, metric)."""
    fieldnames = [
        "input_path", "input_basename", "n", "system",
        "accuracy", "macro_F1",
        "class", "precision", "recall", "f1", "tp", "fp", "fn",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for res in results:
            for system, m in res["metrics"].items():
                for cls in res["classes"]:
                    per = m["per_class"][cls]
                    w.writerow({
                        "input_path": res["input_path"],
                        "input_basename": os.path.basename(res["input_path"]),
                        "n": res["n"],
                        "system": system,
                        "accuracy": f"{m['accuracy']:.4f}",
                        "macro_F1": f"{m['macro_F1']:.4f}",
                        "class": cls,
                        "precision": f"{per['precision']:.4f}",
                        "recall": f"{per['recall']:.4f}",
                        "f1": f"{per['f1']:.4f}",
                        "tp": per["tp"], "fp": per["fp"], "fn": per["fn"],
                    })
    print(f"[compute_asymmetric_metrics] wrote summary: {output_path}", file=sys.stderr)


def write_wide_summary_csv(results: List[Dict], output_path: str):
    """Wide-format summary: one row per file with all three systems side-by-side."""
    fieldnames = ["input_basename", "n"]
    for sys_ in ("Vanilla", "H-Hybrid", "Asymmetric"):
        fieldnames += [f"{sys_}_acc", f"{sys_}_mF1"]
    # Add per-class F1 for the three most common classes
    for sys_ in ("Vanilla", "H-Hybrid", "Asymmetric"):
        for cls_short in ("CONF_F1", "REJ_F1", "NEI_F1"):
            fieldnames += [f"{sys_}_{cls_short}"]
    fieldnames += ["input_path"]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for res in results:
            row = {"input_basename": os.path.basename(res["input_path"]),
                   "n": res["n"],
                   "input_path": res["input_path"]}
            nei_label = res["nei_label"]
            class_map = {"CONF_F1": "CONFIRMED", "REJ_F1": "REJECTED", "NEI_F1": nei_label}
            for sys_ in ("Vanilla", "H-Hybrid", "Asymmetric"):
                m = res["metrics"][sys_]
                row[f"{sys_}_acc"] = f"{m['accuracy']:.4f}"
                row[f"{sys_}_mF1"] = f"{m['macro_F1']:.4f}"
                for short, cls in class_map.items():
                    if cls in m["per_class"]:
                        row[f"{sys_}_{short}"] = f"{m['per_class'][cls]['f1']:.4f}"
                    else:
                        row[f"{sys_}_{short}"] = ""
            w.writerow(row)
    print(f"[compute_asymmetric_metrics] wrote wide summary: {output_path}", file=sys.stderr)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("Usage")[0].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", action="append", default=[],
                        help="Input CSV path (repeatable).")
    parser.add_argument("--scan", default=None,
                        help="Glob pattern to scan for input CSVs (recursive supported).")
    parser.add_argument("--exclude-glob", action="append", default=[],
                        help="Glob patterns to exclude from --scan results (repeatable).")
    parser.add_argument("--output-summary", default=None,
                        help="Path for tidy long-format summary CSV.")
    parser.add_argument("--output-wide", default=None,
                        help="Path for wide-format one-row-per-file summary CSV.")
    parser.add_argument("--output-per-claim-dir", default=None,
                        help="Directory for per-claim CSVs (one per input file).")
    parser.add_argument("--keep-class", default="REJECTED",
                        help="Which class Asymmetric keeps from fusion (default: REJECTED).")
    parser.add_argument("--print-summary", action="store_true",
                        help="Print per-file per-system metrics to stdout.")
    args = parser.parse_args()

    # Collect input paths
    paths = list(args.input)
    if args.scan:
        found = sorted(glob.glob(args.scan, recursive=True))
        for pat in args.exclude_glob:
            excluded = set(glob.glob(pat, recursive=True))
            found = [p for p in found if p not in excluded]
        paths.extend(found)
    paths = [p for p in paths if os.path.exists(p)]

    if not paths:
        print("[compute_asymmetric_metrics] no input files found. Use --input or --scan.",
              file=sys.stderr)
        return 1

    # Default output paths if none specified
    if not args.output_summary and not args.output_wide and not args.output_per_claim_dir:
        args.output_wide = "asymmetric_metrics_summary.csv"
        print(f"[compute_asymmetric_metrics] no outputs specified; defaulting to --output-wide={args.output_wide}",
              file=sys.stderr)

    print(f"[compute_asymmetric_metrics] processing {len(paths)} input file(s)", file=sys.stderr)

    results = []
    for p in paths:
        try:
            r = process_file(p, args.output_per_claim_dir, args.keep_class)
            results.append(r)
            if args.print_summary:
                print(f"\n[{os.path.basename(p)}]  n={r['n']}  classes={r['classes']}")
                for system, m in r["metrics"].items():
                    perstr = "  ".join(
                        f"{cls}={m['per_class'][cls]['f1']:.2f}"
                        for cls in r["classes"]
                    )
                    print(f"  {system:<11}  acc={m['accuracy']:.2f}  mF1={m['macro_F1']:.2f}   {perstr}")
        except Exception as e:
            print(f"[compute_asymmetric_metrics] ERROR on {p}: {e}", file=sys.stderr)

    if args.output_summary:
        write_summary_csv(results, args.output_summary)
    if args.output_wide:
        write_wide_summary_csv(results, args.output_wide)

    return 0


if __name__ == "__main__":
    sys.exit(main())
