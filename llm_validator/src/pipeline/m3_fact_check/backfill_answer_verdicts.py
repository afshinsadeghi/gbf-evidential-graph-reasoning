#!/usr/bin/env python3
"""
backfill_answer_verdicts.py
---------------------------

Rewrite an existing kg_comparison_result_*.csv (or every result CSV under
a folder) with the CANONICAL answer_verdict values from answer_verdicts.json.
Recomputes the two vs-answer correctness columns from the swapped
verdicts so accuracy stats become consistent across runs of the same
fusion method — without needing a full pipeline rerun.

What gets rewritten per row:
    answer_verdict                 → cached canonical verdict for this claim
    with_kg_vs_answer_is_correct   → (with_kg_verdict    == canonical) as bool
    without_kg_vs_answer_is_correct→ (without_kg_verdict == canonical) as bool
    with_kg_direct_match           → same as with_kg_vs_answer_is_correct
    without_kg_direct_match        → same as without_kg_vs_answer_is_correct

The `with_kg_llm_accuracy` / `without_kg_llm_accuracy` columns (which are
`compare_with_answer`'s "nuanced" LLM-judged accuracy — non-deterministic
by design) are LEFT ALONE; only the plain-string correctness flags are
recomputed. Reason: your check showed 100% agreement between LLM-judged
and direct-match on 70 paired claims, so the LLM columns are consistent
with the direct-match ones, and touching them would blur the accountability.

Other columns (verdicts, explanations, kg_helps, timestamps) are preserved
verbatim.

Usage:
    # Backfill a single result CSV in-place (writes a .bak first)
    python3 backfill_answer_verdicts.py \
        --verdicts answer_verdicts.json \
        --result-csv results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_20260710_222614.csv

    # Backfill every kg_comparison_result_*.csv under a folder
    python3 backfill_answer_verdicts.py \
        --verdicts answer_verdicts.json \
        --results-dir results/scores_averitec_v2
        # (--results-dir recurses one level: every immediate subfolder scanned)

    # Backup-free rewrite (dangerous — use only if the CSV is version-controlled)
    python3 backfill_answer_verdicts.py --verdicts ... --result-csv ... --no-backup
"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys
from typing import Dict, List, Tuple


VS_ANSWER_COLS = {
    "with_kg_vs_answer_is_correct":    "with_kg_verdict",
    "without_kg_vs_answer_is_correct": "without_kg_verdict",
}
DIRECT_MATCH_COLS = {
    "with_kg_direct_match":    "with_kg_verdict",
    "without_kg_direct_match": "without_kg_verdict",
}


def _load_verdicts(path: str) -> Dict[str, str]:
    with open(path) as f:
        raw = json.load(f)
    return {str(k): v["verdict"] for k, v in raw.items() if v.get("verdict")}


def _norm(v):
    return (v or "").strip().upper()


def backfill_one(csv_path: str, verdicts: Dict[str, str], make_backup: bool) -> Tuple[int, int, int]:
    """
    Rewrite csv_path in place.

    Returns:
        (n_rows_touched, n_rows_missing_canonical, n_rows_answer_changed)
    """
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows: List[Dict] = list(reader)

    if "claim_id" not in fieldnames or "answer_verdict" not in fieldnames:
        raise ValueError(f"{csv_path}: missing claim_id/answer_verdict columns")

    if make_backup:
        shutil.copy2(csv_path, csv_path + ".bak")

    n_touched = 0
    n_missing = 0
    n_changed = 0

    for row in rows:
        cid = str(row["claim_id"])
        canonical = verdicts.get(cid)
        if canonical is None:
            n_missing += 1
            continue

        old_answer = row.get("answer_verdict", "")
        if _norm(old_answer) != _norm(canonical):
            n_changed += 1
        row["answer_verdict"] = canonical

        for correctness_col, verdict_col in VS_ANSWER_COLS.items():
            if correctness_col in fieldnames:
                model_verdict = row.get(verdict_col, "")
                row[correctness_col] = "True" if _norm(model_verdict) == _norm(canonical) else "False"

        for match_col, verdict_col in DIRECT_MATCH_COLS.items():
            if match_col in fieldnames:
                model_verdict = row.get(verdict_col, "")
                row[match_col] = "True" if _norm(model_verdict) == _norm(canonical) else "False"

        n_touched += 1

    with open(csv_path, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return n_touched, n_missing, n_changed


def _iter_result_csvs(results_dir: str):
    # kg_comparison_result_{mode}_{fusion}_{timestamp}.csv, one directory deep
    for sub in sorted(os.listdir(results_dir)):
        d = os.path.join(results_dir, sub)
        if not os.path.isdir(d):
            continue
        for path in sorted(glob.glob(os.path.join(d, "kg_comparison_result_*.csv"))):
            yield path


def main():
    parser = argparse.ArgumentParser(
        description="Backfill answer_verdict + vs-answer correctness columns in existing result CSVs with the canonical values from answer_verdicts.json"
    )
    parser.add_argument("--verdicts", required=True, help="Path to answer_verdicts.json")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--result-csv", help="Single kg_comparison_result_*.csv to rewrite")
    src.add_argument("--results-dir", help="Rewrite every kg_comparison_result_*.csv under any immediate subfolder")
    parser.add_argument("--no-backup", action="store_true", help="Skip writing a .bak sibling; only use if the CSV is version-controlled")
    args = parser.parse_args()

    verdicts = _load_verdicts(args.verdicts)
    if not verdicts:
        sys.exit(f"No verdicts loaded from {args.verdicts}")
    print(f"Loaded canonical verdicts for {len(verdicts)} claim ids from {args.verdicts}")

    paths = [args.result_csv] if args.result_csv else list(_iter_result_csvs(args.results_dir))
    if not paths:
        sys.exit(f"No result CSVs found under {args.results_dir}")

    grand_touched = grand_missing = grand_changed = 0
    for p in paths:
        try:
            touched, missing, changed = backfill_one(p, verdicts, make_backup=not args.no_backup)
        except Exception as e:
            print(f"  SKIP {p}: {e}")
            continue
        grand_touched += touched
        grand_missing += missing
        grand_changed += changed
        print(f"  {p}: {touched} rows updated  ({changed} answer_verdicts changed, {missing} rows without canonical entry)")

    print()
    print(f"Total rows updated:                 {grand_touched}")
    print(f"Total answer_verdicts changed:      {grand_changed}   (rows where old != canonical)")
    print(f"Rows without a canonical verdict:   {grand_missing}   (left untouched)")


if __name__ == "__main__":
    main()
