#!/usr/bin/env python3
"""
make_no_kg_baseline_csv.py
--------------------------

Convert any kg_comparison_result_*.csv into a synthetic result CSV that
represents the *vanilla-LLM-only, no-KG* baseline as if it were a
first-class "fusion method" — so it drops straight into pairs.txt for
bootstrap_ci.py and sweep_retrieval_quality.py without any code changes.

How it works
------------
Every pipeline result CSV already carries per-claim `without_kg_verdict`
and `without_kg_vs_{answer,human}_is_correct` columns, computed by
`KGComparisonVerifier.verify_without_kg` — the LLM's judgment on the
claim alone, no evidence. Those columns are identical across fusion
methods (fusion doesn't touch the without-KG path), so any run's CSV
is an equally valid source.

This script writes a NEW CSV where:
    - `with_kg_verdict`                    ← `without_kg_verdict`
    - `with_kg_vs_answer_is_correct`       ← `without_kg_vs_answer_is_correct`
    - `with_kg_vs_human_is_correct`        ← `without_kg_vs_human_is_correct`
    - `answer_verdict`, `human_verdict`, `claim_id`, `claim`, `answer` unchanged
    - explanation-flavoured columns emptied (there IS no with-KG explanation
      for the without-KG method)
    - the `without_kg_*` columns are left intact for anyone who wants
      to sanity-check the swap

Downstream tools (`bootstrap_ci.py`, `sweep_retrieval_quality.py`,
`compare_fusion_baselines.py`) all read the `with_kg_*` columns, so
this file behaves for them exactly like a real "method run".

Usage:
    python3 make_no_kg_baseline_csv.py \
        --source results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_20260710_222614.csv \
        --output-dir results/scores_averitec_baseline/vanilla_llm_no_kg

The output filename follows the pipeline's own naming convention so it's
recognisable to `compare_fusion_baselines.py`:
    kg_comparison_result_<mode>_no_kg_<sourcestamp>.csv
"""
import argparse
import csv
import os
import re
from typing import Optional


RESULT_FILENAME_RE = re.compile(
    r'^(?P<prefix>kg_comparison_result)_(?P<mode>docs|gold|answer)'
    r'_(?P<fusion>[^_]+(?:_[^_]+)?)_(?P<ts>\d{8}_\d{6})\.csv$'
)


# with_kg_verdict / with_kg_vs_answer_is_correct / with_kg_vs_human_is_correct
# are the three columns downstream analysis actually reads. Everything else is
# either preserved verbatim (claim/answer/reference verdicts) or blanked (the
# with-KG explanation string, which has no meaningful without-KG analog).
SWAP_MAP = {
    "with_kg_verdict":                 "without_kg_verdict",
    "with_kg_vs_answer_is_correct":    "without_kg_vs_answer_is_correct",
    "with_kg_vs_human_is_correct":     "without_kg_vs_human_is_correct",
    "with_kg_llm_accuracy":            "without_kg_llm_accuracy",
    "with_kg_direct_match":            "without_kg_direct_match",
}

BLANK_COLUMNS = {
    # No with-KG explanation exists for the no-KG method.
    "with_kg_explanation",
    "logical_explanation",
    # kg_helps is defined only when comparing with-vs-without-KG on the same
    # method; for this synthetic "no-KG method" both sides collapse to the
    # same value so kg_helps is meaningless -- blank it.
    "kg_helps",
    "kg_helps_direct",
}


def parse_source_name(path: str) -> Optional[dict]:
    m = RESULT_FILENAME_RE.match(os.path.basename(path))
    return m.groupdict() if m else None


def build_output_path(source: str, output_dir: str) -> str:
    parsed = parse_source_name(source)
    if parsed is None:
        base = os.path.splitext(os.path.basename(source))[0]
        return os.path.join(output_dir, f"{base}_asnokg.csv")
    return os.path.join(
        output_dir,
        f"kg_comparison_result_{parsed['mode']}_no_kg_{parsed['ts']}.csv"
    )


def convert(source: str, output_dir: str) -> str:
    """
    Read `source`, produce a new CSV with without_kg -> with_kg column swaps.
    Returns the path of the newly written CSV.
    """
    os.makedirs(output_dir, exist_ok=True)
    output = build_output_path(source, output_dir)
    with open(source, newline='') as f:
        reader = csv.DictReader(f)
        original_fields = reader.fieldnames or []
        rows = list(reader)

    # Preserve the source's column order verbatim so downstream diff tools
    # can align rows one-to-one.
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=original_fields)
        writer.writeheader()
        for row in rows:
            new_row = dict(row)  # copy
            for target_col, source_col in SWAP_MAP.items():
                if source_col in row and target_col in original_fields:
                    new_row[target_col] = row[source_col]
            for col in BLANK_COLUMNS:
                if col in original_fields:
                    new_row[col] = ""
            writer.writerow(new_row)

    return output


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert a kg_comparison_result_*.csv into a synthetic no-KG "
            "(vanilla LLM) baseline CSV usable by bootstrap_ci.py / "
            "sweep_retrieval_quality.py / compare_fusion_baselines.py."
        )
    )
    parser.add_argument(
        "--source", type=str, required=True,
        help="Any kg_comparison_result_<mode>_<fusion>_<timestamp>.csv produced by the pipeline"
    )
    parser.add_argument(
        "--output-dir", type=str, required=True,
        help="Where to write the synthetic no-KG CSV"
    )
    args = parser.parse_args()

    out_path = convert(args.source, args.output_dir)
    print(f"Wrote synthetic no-KG baseline: {out_path}")


if __name__ == "__main__":
    main()
