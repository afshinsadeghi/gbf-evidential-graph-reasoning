#!/usr/bin/env python3
"""
four_axis_triple_scorer.py
--------------------------
Second-pass triple scorer that extracts FOUR INDEPENDENT axes per triple:

  1. DIRECTION      : -1 (refuting) | 0 (neutral) | +1 (supporting)
  2. DIRECTNESS     : 0 (silent) | 1 (indirect/implied) | 2 (explicit)
  3. RELEVANCE      : 0 (topical but silent on assertion) | 1 (partial) | 2 (exact)
  4. NUMERIC_TEMPORAL: "na" | "match" | "mismatch" | "partial"

These axes are deliberately independent — a triple can be directly stated (directness=2)
yet irrelevant (relevance=0), or highly relevant yet only indirect (directness=1).

The scorer:
  - Reads an existing scored_triples_{mode}.csv (from the primary scorer)
  - Calls the LLM once per triple with the 4-axis prompt
  - Caches results to a JSON file (keyed by claim_id + triple fingerprint)
  - Writes a new CSV: scored_triples_{mode}_4axis.csv with the extra columns

The 4-axis scores are NOT used to replace (E, W) in the DST pipeline — they are
additional features for:
  (a) H-GBF-DST compound identification (group_identifier.py can use them)
  (b) Ablation studies: does RELEVANCE+DIRECTNESS predict verdict better than E·W?
  (c) Error analysis: which axis explains the most errors?

Usage:
    python3 four_axis_triple_scorer.py \\
        --mode gold \\
        --scored-csv results/scores_averitec_baseline_rescored_indirect/gold/scored_triples_gold.csv \\
        --claims-dir data/kg_extraction_all_v2 \\
        --output-csv results/scores_averitec_baseline_rescored_indirect/gold/scored_triples_gold_4axis.csv \\
        --cache-json results/scores_averitec_baseline_rescored_indirect/gold/four_axis_cache_gold.json \\
        [--llm-name gpt-4.1] \\
        [--max-claims N]

Run from kg_rag_llm_validation/ directory.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

# ── LLM caller (same as the rest of the pipeline) ─────────────────────────────
_m3_dir = os.path.dirname(os.path.abspath(__file__))
_pipeline_dir = os.path.dirname(_m3_dir)
sys.path.insert(0, _m3_dir)
sys.path.insert(0, _pipeline_dir)






# ── Prompt ─────────────────────────────────────────────────────────────────────
FOUR_AXIS_PROMPT = """\
You are scoring ONE knowledge-graph triple as evidence for a specific claim.

CLAIM: {claim_text}
TRIPLE: {subject} | {predicate} | {object}

Score the triple on FOUR INDEPENDENT axes. The axes are deliberately separate —
a triple can be directly stated yet irrelevant, or highly relevant yet only
indirect, or supportive in direction yet numerically wrong. Judge each axis
strictly on its own terms. Do NOT let a high score on one axis pull another up.

────────────────────────────────────────────────────────
1. DIRECTION  — which way does the triple point, if at all?
   -1 = points AGAINST the claim (refuting)
    0 = points neither way
   +1 = points TOWARD the claim (supporting)
   Judge direction ONLY. A weak or barely-relevant triple can still have a
   clear direction; a highly relevant triple can still be neutral in direction.

2. DIRECTNESS — how explicitly does the triple STATE its content?
    0 = does not state the relevant fact at all
    1 = indirect: the fact is adjacent, implied, or must be inferred
    2 = direct: the triple explicitly states the fact in question
   Judge how plainly it is stated, NOT whether that helps the claim. A triple
   can directly state something (directness=2) that is irrelevant to the claim.

3. RELEVANCE  — does it address the claim's SPECIFIC assertion?
    0 = topically related but SILENT on the specific assertion (or off-topic)
    1 = addresses part of the assertion, or one of several sub-parts
    2 = addresses the exact assertion the claim makes
   A triple can be about the correct topic and still score 0 here if it does
   not speak to what the claim specifically asserts. This axis is about the
   assertion, not the subject matter.

4. NUMERIC_TEMPORAL — only if the claim makes a quantity/date/comparison claim
   AND the triple carries a comparable value:
   "na"       = claim has no numeric/temporal assertion, OR triple has no
                comparable value (use this for most triples)
   "match"    = the triple's value satisfies the claim's numeric/temporal
                assertion (e.g. claim "over 2M", triple "2.4M")
   "mismatch" = the triple's value contradicts it (e.g. claim "over 2M",
                triple "1.3M"; or claim "before 1990", triple "1994")
   "partial"  = a related value that neither confirms nor contradicts
   Do the actual comparison. A triple can be DIRECTION=+1 (looks supportive)
   yet NUMERIC_TEMPORAL="mismatch" because the number is close but wrong.
────────────────────────────────────────────────────────

Calibration (note how the axes vary INDEPENDENTLY):

CLAIM: "The city's population exceeded 2 million in 2020."
TRIPLE: Springfield | population | 1,300,000
→ {{"direction": -1, "directness": 2, "relevance": 2, "numeric_temporal": "mismatch"}}
   (directly stated, exactly on the assertion, but the number refutes it)

CLAIM: "The governor closed both schools and workplaces."
TRIPLE: Governor Smith | ordered | school closures
→ {{"direction": 1, "directness": 2, "relevance": 1, "numeric_temporal": "na"}}
   (directly confirms ONE sub-part → relevance=1, not 2; says nothing on
   workplaces)

CLAIM: "The senator opposed the healthcare bill."
TRIPLE: Senator Jones | is a member of | Senate Finance Committee
→ {{"direction": 0, "directness": 2, "relevance": 0, "numeric_temporal": "na"}}
   (a directly-stated fact about the right person that is SILENT on the
   claim's assertion → relevance=0 despite directness=2)

────────────────────────────────────────────────────────
Respond with ONLY a JSON object on a single line, no explanation:
{{"direction": <-1|0|1>, "directness": <0|1|2>, "relevance": <0|1|2>, "numeric_temporal": <"na"|"match"|"mismatch"|"partial">}}
"""

# ── Output CSV fields ──────────────────────────────────────────────────────────
# Original fields from scored_triples_{mode}.csv + 4 new axes
ORIGINAL_FIELDS = ["claim_id", "subject", "predicate", "object",
                   "polarity", "score", "strength", "reasoning"]
FOUR_AXIS_FIELDS = ["direction", "directness", "relevance", "numeric_temporal"]
OUTPUT_FIELDS = ORIGINAL_FIELDS + FOUR_AXIS_FIELDS


# ── Cache helpers ──────────────────────────────────────────────────────────────
def _triple_key(claim_id: str, subject: str, predicate: str, obj: str) -> str:
    """Stable cache key for a (claim_id, triple) pair."""
    return f"{claim_id}||{subject}||{predicate}||{obj}"


def load_cache(cache_path: str) -> Dict[str, dict]:
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARN] Could not load cache {cache_path}: {e}")
    return {}


def save_cache(cache: Dict[str, dict], cache_path: str) -> None:
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)


# ── LLM call + parsing ─────────────────────────────────────────────────────────
VALID_NT = {"na", "match", "mismatch", "partial"}


def parse_four_axis(response: str) -> Optional[dict]:
    """Extract the JSON object from the LLM response. Returns None on failure."""
    # Try to find a JSON object anywhere in the response
    match = re.search(r'\{[^{}]+\}', response, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    # Validate and coerce
    direction = obj.get("direction")
    directness = obj.get("directness")
    relevance = obj.get("relevance")
    nt = str(obj.get("numeric_temporal", "na")).lower().strip()

    try:
        direction = int(direction)
        directness = int(directness)
        relevance = int(relevance)
    except (TypeError, ValueError):
        return None

    if direction not in (-1, 0, 1):
        return None
    if directness not in (0, 1, 2):
        return None
    if relevance not in (0, 1, 2):
        return None
    if nt not in VALID_NT:
        nt = "na"

    return {
        "direction": direction,
        "directness": directness,
        "relevance": relevance,
        "numeric_temporal": nt,
    }


def score_triple_four_axis(
    llm,
    claim_text: str,
    subject: str,
    predicate: str,
    obj: str,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> dict:
    """Call the LLM with the 4-axis prompt and return parsed scores.
    Falls back to all-zero/na on persistent failure."""
    prompt = FOUR_AXIS_PROMPT.format(
        claim_text=claim_text,
        subject=subject,
        predicate=predicate,
        object=obj,
    )
    for attempt in range(max_retries):
        try:
            response = llm.call(prompt)
            result = parse_four_axis(response)
            if result is not None:
                return result
            print(f"  [WARN] Could not parse response (attempt {attempt+1}): {response[:120]}")
        except Exception as e:
            print(f"  [ERROR] LLM call failed (attempt {attempt+1}): {e}")
        if attempt < max_retries - 1:
            time.sleep(retry_delay)

    # Fallback: neutral on all axes
    return {"direction": 0, "directness": 0, "relevance": 0, "numeric_temporal": "na"}


# ── Claims loader ──────────────────────────────────────────────────────────────
def load_claims(claims_dir: str) -> Dict[str, str]:
    claims = {}
    for fname in os.listdir(claims_dir):
        m = re.match(r'^claim_(\d+)\.txt$', fname)
        if m:
            with open(os.path.join(claims_dir, fname)) as f:
                claims[m.group(1)] = f.read().strip()
    return claims


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="4-axis triple scorer for H-GBF-DST")
    parser.add_argument("--mode", default="gold", choices=["gold", "docs", "answer", "pubhealth"],
                        help="Evidence mode (used for default path construction)")
    parser.add_argument("--scored-csv", required=True,
                        help="Input: scored_triples_{mode}.csv from primary scorer")
    parser.add_argument("--claims-dir", required=True,
                        help="Directory with claim_{id}.txt files")
    parser.add_argument("--output-csv", required=True,
                        help="Output: scored_triples_{mode}_4axis.csv")
    parser.add_argument("--cache-json", required=True,
                        help="JSON cache file (keyed by claim_id+triple fingerprint)")
    parser.add_argument("--llm-name", default="gpt-4.1",
                        help="LLM model name (default: gpt-4.1)")
    parser.add_argument("--max-claims", type=int, default=None,
                        help="Stop after N claims (for testing)")
    parser.add_argument("--save-every", type=int, default=50,
                        help="Save cache every N triples (default: 50)")
    args = parser.parse_args()

    # ── Setup ──

    if args.llm_name == "gpt-4.1":
        from m3_fact_check.simple_llm_caller_gpt import SimpleLLMCaller as SimpleLLMCaller
    elif args.llm_name == "Gemma-4-26B-A4B-IT" or args.llm_name == "gemma":
        from m3_fact_check.simple_llm_caller_gemma import SimpleLLMCaller as SimpleLLMCaller
    elif args.llm_name == "Qwen3.5-35B-A3B-fp8" or args.llm_name == "qwen":
        from m3_fact_check.simple_llm_caller_qwen import SimpleLLMCaller as SimpleLLMCaller
    elif args.llm_name == "llama-3.3-70b-instruct-awq" or args.llm_name == "lamma":
        from m3_fact_check.simple_llm_caller_lamma import SimpleLLMCaller as SimpleLLMCaller


    llm = SimpleLLMCaller()
    #if args.llm_name:
    #    llm._set_llm_name(args.llm_name)
    #print(f"[INFO] LLM: {llm._llm_name}")
    print(f"[INFO] LLM: {args.llm_name}")

    claims = load_claims(args.claims_dir)
    print(f"[INFO] Loaded {len(claims)} claims from {args.claims_dir}")

    cache = load_cache(args.cache_json)
    print(f"[INFO] Cache: {len(cache)} entries loaded from {args.cache_json}")

    # ── Read input CSV ──
    with open(args.scored_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"[INFO] Input: {len(rows)} triples from {args.scored_csv}")

    # ── Group by claim_id ──
    from collections import defaultdict
    by_claim = defaultdict(list)
    for row in rows:
        by_claim[row["claim_id"]].append(row)

    claim_ids = sorted(by_claim.keys(), key=lambda x: int(x) if x.isdigit() else x)
    if args.max_claims:
        claim_ids = claim_ids[:args.max_claims]
        print(f"[INFO] Processing first {args.max_claims} claims")

    # ── Score ──
    output_rows = []
    n_cached = 0
    n_new = 0
    n_triples_since_save = 0

    for ci, claim_id in enumerate(claim_ids):
        claim_text = claims.get(claim_id, "")
        if not claim_text:
            print(f"  [WARN] No claim text for claim_id={claim_id}, skipping")
            continue

        triples = by_claim[claim_id]
        print(f"[{ci+1}/{len(claim_ids)}] claim_id={claim_id}  n_triples={len(triples)}")

        for row in triples:
            subj = row.get("subject", "")
            pred = row.get("predicate", "")
            obj  = row.get("object", "")
            key  = _triple_key(claim_id, subj, pred, obj)

            if key in cache:
                axes = cache[key]
                n_cached += 1
            else:
                axes = score_triple_four_axis(llm, claim_text, subj, pred, obj)
                cache[key] = axes
                n_new += 1
                n_triples_since_save += 1

                if n_triples_since_save >= args.save_every:
                    save_cache(cache, args.cache_json)
                    print(f"  [CACHE] Saved {len(cache)} entries to {args.cache_json}")
                    n_triples_since_save = 0

            out_row = {f: row.get(f, "") for f in ORIGINAL_FIELDS}
            out_row.update(axes)
            output_rows.append(out_row)

    # ── Final cache save ──
    save_cache(cache, args.cache_json)
    print(f"\n[INFO] Cache: {len(cache)} total entries saved to {args.cache_json}")
    print(f"[INFO] Triples: {n_cached} from cache, {n_new} new LLM calls")

    # ── Write output CSV ──
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"[INFO] Output: {len(output_rows)} rows written to {args.output_csv}")


if __name__ == "__main__":
    main()
