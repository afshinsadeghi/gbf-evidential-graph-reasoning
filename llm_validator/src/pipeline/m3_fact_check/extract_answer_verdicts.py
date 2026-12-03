#!/usr/bin/env python3
"""
extract_answer_verdicts.py
--------------------------

Compute the *canonical* reference verdict for every claim once, and cache
the result on disk as answer_verdicts.json. Downstream pipeline runs load
from this file instead of asking the LLM to re-parse the reference
"answer" text every run — eliminating the drift where two runs of the
SAME fusion method saw different `answer_verdict` values for the same
claim and thus different accuracy numbers.

For each `expected_answer_<id>.txt` in the configured `answers_dir`, we
call `KGComparisonVerifier.get_answer_verdict()` once and write

    {"<claim_id>": {
         "verdict": "CONFIRMED" | "REJECTED" | "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE",
         "answer_text": "<verbatim expected_answer_<id>.txt content>",
         "extracted_at": "<UTC ISO timestamp>",
         "model": "<self._llm_name at extraction time>",
     },
     ...}

The `answer_text` snapshot lets you re-run the extraction later against a
different LLM and diff verdicts without having to touch the answer files
themselves; `extracted_at` and `model` are just provenance breadcrumbs.

Usage:
    python3 extract_answer_verdicts.py \
        --config kg_comparison_config.yaml \
        --output answer_verdicts.json

Or scope to a range of claim ids (default = every expected_answer_*.txt
found in `answers_dir`):

    python3 extract_answer_verdicts.py \
        --config kg_comparison_config.yaml \
        --output answer_verdicts.json \
        --topics 0-9,15,20-25
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

from kg_comparison_verifier import KGComparisonVerifier


def _parse_topics(spec: str):
    ids = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            ids.update(range(int(lo), int(hi) + 1))
        else:
            ids.add(int(chunk))
    return ids


def _load_existing(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Extract canonical answer_verdicts.json (one LLM call per claim, then cached forever)"
    )
    parser.add_argument("--config", required=True,
                        help="YAML config used to locate answers/claims dirs (same one you'd pass to kg_comparison_verifier.py)")
    parser.add_argument("--output", required=True,
                        help="Path to write answer_verdicts.json (JSON dict keyed by claim_id string)")
    parser.add_argument("--topics", default=None,
                        help='Range/list of claim ids to (re-)extract, e.g. "0-19" or "0,1,5,10". '
                             'Default: every claim with an answer file. Use this to smoke-test '
                             'on a small subset before extracting the full set.')
    parser.add_argument("--force", action="store_true",
                        help="Re-extract verdicts even for claim ids already present in --output. Default: skip claims already cached (idempotent).")
    args = parser.parse_args()

    verifier = KGComparisonVerifier(config_path=args.config)
    config = verifier.config or {}
    claims_dir = config.get("source_triples_dir") or config.get("claims_dir")
    answers_dir = config.get("answers_dir") or config.get("answers_file") or claims_dir
    if not claims_dir or not answers_dir:
        sys.exit("Config must supply claims_dir/source_triples_dir and answers_dir")

    claims = verifier.load_claims(claims_dir)
    answers = verifier.load_answers(answers_dir)

    # Filter by --topics if given
    if args.topics:
        wanted = _parse_topics(args.topics)
        claims = {k: v for k, v in claims.items() if int(k) in wanted}
        answers = {k: v for k, v in answers.items() if int(k) in wanted}

    cache = _load_existing(args.output)
    extracted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model = getattr(verifier.llm_caller, "_llm_name", "unknown")

    n_new = 0
    n_skipped_cached = 0
    n_no_answer = 0

    # Iterate in claim_id order for stable JSON diffs later.
    for cid in sorted(claims.keys(), key=lambda x: int(x)):
        if cid not in answers:
            n_no_answer += 1
            continue

        if not args.force and cid in cache and cache[cid].get("verdict"):
            n_skipped_cached += 1
            continue

        claim_text = claims[cid]
        answer_text = answers[cid]
        result = verifier.get_answer_verdict(claim_text, answer_text)
        verdict = result.get("verdict", "ERROR")
        cache[cid] = {
            "verdict": verdict,
            "answer_text": answer_text,
            "extracted_at": extracted_at,
            "model": model,
        }
        n_new += 1
        print(f"[{cid}] {verdict}")

        # Checkpoint after every claim so a Ctrl-C mid-extraction still leaves
        # a partial cache on disk (idempotent — future runs skip claims already present).
        with open(args.output, "w") as f:
            json.dump(cache, f, indent=2, sort_keys=True)

    print()
    print(f"New verdicts extracted:  {n_new}")
    print(f"Already-cached skipped:  {n_skipped_cached}   (use --force to overwrite)")
    print(f"Claims without answers:  {n_no_answer}")
    print(f"Total entries in {args.output}: {len(cache)}")


if __name__ == "__main__":
    main()
