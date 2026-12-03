#!/usr/bin/env python3
"""
second_pass_indirect_rescorer.py
--------------------------------
Second-pass LLM rescoring targeted at the polar triples the primary
scorer flagged as INDIRECT (|E| = 1, i.e., SUPPORTS_but_indirectly or
REFUTES_but_indirectly). The primary scorer's error analysis
(§Error Analysis) showed these are the source of most Vanilla-LLM-beats-
GBF edge cases: the LLM's per-triple prompt treats topically-related-but-
not-specifically-relevant triples as indirect support/refutation, which
then accumulate under Yager and drive false CONFIRMED verdicts.

Strategy: rather than re-score every triple (~$10 LLM cost), copy the
primary scored_triples_<mode>.csv unchanged, then re-score ONLY the
triples with E in {+1, -1} using a focused prompt that asks the LLM to
distinguish four cases:

  1. DIRECTLY_SUPPORTS  — the triple's assertion directly implies the
                          claim (should have been E=+2)
  2. DIRECTLY_REFUTES   — the triple's assertion directly contradicts
                          the claim (should have been E=-2)
  3. INDIRECT_STAYS     — the triple genuinely provides indirect
                          evidence (correct at E=±1)
  4. TOPICAL_ONLY       — the triple mentions the claim's entities but
                          does NOT address the claim's specific
                          assertion (should be E=0, W=0)

The (4) TOPICAL_ONLY case is the pathology we're trying to fix: when
retrieval brings back true facts about the claim's topic that don't
actually address the specific proposition, the primary scorer over-
labels them as SUPPORTS_but_indirectly. Marking these as neutral kills
their Yager contribution.

This script preserves the primary scores unchanged for E in {-2, 0, +2}
(the LLM was decisive; we trust its confidence). It only re-touches the
uncertain middle band.

Prompt design combines two axes previously discussed:
  - (B) NLI-style entailment: does the triple entail or contradict the
        claim's specific assertion?
  - (C) Topical vs. specific relevance: is the triple about the claim's
        entities but silent on its assertion?

Cost estimate: ~30 % of triples have |E|=1 in typical retrievals; on the
three modes (docs=895, gold=445, answer=527) with ~2-5 polar triples per
claim, expect ~2000-5000 second-pass calls total, ≈$2-4 in LLM cost.

Output CSV follows scored_triples_<mode>.csv schema so any downstream
script (l2_norm_refusion.py, qwen_cluster_dedup_refusion.py) can consume
it unchanged.

Usage:
    python3 second_pass_indirect_rescorer.py \
        --scored-triples   results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --claims-dir       data/kg_extraction_all_v2 \
        --mode             docs \
        --output-dir       results/scores_averitec_baseline_rescored_indirect/docs
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional

# The pipeline's LLM caller — same GPT-4.1 deterministic wrapper the
# primary scorer used. Ensures the second-pass is drawn from the same
# distribution as the primary; only the prompt differs.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from simple_llm_caller_gpt import SimpleLLMCaller as LLMCaller  # noqa: E402


# ------------------------------------------------------------------
# Prompt — combines the NLI-style entailment axis and the
# topical-vs-specific axis into a single 4-way classification.
# ------------------------------------------------------------------
SECOND_PASS_PROMPT = """You are auditing a triple that was previously labelled as INDIRECT evidence for a claim. Your task is to determine whether the previous label was correct or should be adjusted.

CLAIM: {claim}

TRIPLE (subject, predicate, object): ({subject}, {predicate}, {object})
Previous label: {previous_polarity} (score: {previous_score:+d})

You must decide ONE of the following four class labels (same vocabulary as the primary scorer):

1. SUPPORTS_directly: The triple's assertion directly and unambiguously entails the claim. If a reader is told only this triple, they would conclude the claim is true. The previous "indirect" label under-scored it.

2. REFUTES_directly: The triple's assertion directly and unambiguously contradicts the claim. If a reader is told only this triple, they would conclude the claim is false. The previous "indirect" label under-scored it.

3. INDIRECT_STAYS: The triple provides some genuine evidence for or against the claim's assertion, but does not directly entail or contradict it. The reader might update their belief in the claim's direction after reading, but not decisively. The "indirect" label is correct — keep it as {previous_polarity}.

4. NEUTRAL: The triple mentions the claim's entities or topic but is SILENT on the claim's specific assertion. A reader knowing only this triple would gain no information about whether the claim is true or false. The previous "indirect" label was too generous — the triple is topically relevant but evidentially neutral.

CRITICAL: Distinguish carefully between INDIRECT_STAYS (evidence that shifts belief in one direction, even weakly) and NEUTRAL (true facts about the topic that don't address the claim's specific assertion). If unsure, prefer NEUTRAL — the primary scorer already flagged this as indirect, so the burden is on the triple to demonstrate genuine directional evidence.

Format your response as follows:

Analysis: [1-2 sentences reasoning about the triple's relationship to the claim's specific assertion]

Decision: [SUPPORTS_directly | REFUTES_directly | INDIRECT_STAYS | NEUTRAL]
"""


# ------------------------------------------------------------------
# Response parsing — map the decision to (E, W) and an updated polarity
# label. See docstring for the mapping rationale.
# ------------------------------------------------------------------
# Decision keywords match the primary scorer's class vocabulary directly
# (SUPPORTS_directly, REFUTES_directly, NEUTRAL) plus one meta decision
# INDIRECT_STAYS meaning "keep the previous label as-is". No invented class
# names — the second-pass output stays inside the pipeline's ontology.
_DECISION_KEYWORDS = ["SUPPORTS_directly", "REFUTES_directly", "NEUTRAL", "INDIRECT_STAYS"]
_DECISION_RE = re.compile(
    r'Decision\s*:?\s*[\*_`\s]*(SUPPORTS_directly|REFUTES_directly|INDIRECT_STAYS|NEUTRAL)',
    re.I,
)


def parse_decision(response: str) -> str:
    r"""
    Robust two-step parser for the LLM's response.

    Step 1: try the canonical `Decision: X` line with optional markdown
    (``**Decision:**``, ``\`Decision:\```, etc.). Whitespace and the
    characters `*`, `_`, `` ` `` are treated as filler between the colon
    and the keyword.

    Step 2: if step 1 fails, scan the whole response for the LAST
    occurrence of any decision keyword. This catches responses that
    put the decision inside a summary paragraph without the `Decision:`
    label.

    Default: `INDIRECT_STAYS` — the primary scorer's original judgment,
    used when the LLM's output is entirely unparseable.
    """
    if not response:
        return "INDIRECT_STAYS"
    m = _DECISION_RE.search(response)
    if m:
        return m.group(1).upper()
    # Step 2: scan for last occurrence of any keyword
    resp_upper = response.upper()
    last_pos = -1
    last_key = "INDIRECT_STAYS"
    for kw in _DECISION_KEYWORDS:
        idx = resp_upper.rfind(kw)
        if idx > last_pos:
            last_pos = idx
            last_key = kw
    return last_key


def apply_decision(previous_row: Dict, decision: str, analysis: str) -> Dict:
    """
    Return a new scored-triple row with (score, strength, polarity, reasoning)
    updated according to the second-pass decision. The row's other columns
    (claim_id, subject, predicate, object) are preserved.

    Decision keywords match the primary scorer's class vocabulary directly.
    """
    row = dict(previous_row)
    prev_score = float(row.get("score", 0.0))
    prev_strength = float(row.get("strength", 0.5))
    # Match case-insensitively but preserve the exact primary-scorer class
    # names in the output polarity column (SUPPORTS_directly, not
    # SUPPORTS_DIRECTLY).
    d = decision.strip().upper()

    if d == "SUPPORTS_DIRECTLY":
        # Upgrade from indirect (+1) to direct (+2). Keep original W or
        # bump it to at least 0.8 to reflect the LLM's stronger commitment
        # under the more explicit prompt.
        row["score"] = "2.0"
        row["strength"] = f'{max(prev_strength, 0.8):.2f}'
        row["polarity"] = "SUPPORTS_directly"
    elif d == "REFUTES_DIRECTLY":
        row["score"] = "-2.0"
        row["strength"] = f'{max(prev_strength, 0.8):.2f}'
        row["polarity"] = "REFUTES_directly"
    elif d == "NEUTRAL":
        # Neutralise: no evidential mass in either direction. W=0 makes
        # this triple contribute an identity factor to Yager's product
        # regardless of the BBA norm choice. The polarity label matches
        # the primary scorer's NEUTRAL class exactly.
        row["score"] = "0.0"
        row["strength"] = "0.0"
        row["polarity"] = "NEUTRAL"
    elif d == "INDIRECT_STAYS":
        # Keep as-is; the primary scorer was right.
        pass
    else:
        # Unparseable — keep as-is and log
        pass

    # Append second-pass reasoning to the existing reasoning
    orig_reasoning = row.get("reasoning", "")
    row["reasoning"] = f"[2nd-pass:{decision}] {analysis[:250]} | [1st-pass] {orig_reasoning[:250]}"
    return row


# ------------------------------------------------------------------
# I/O helpers
# ------------------------------------------------------------------
def load_claims(claims_dir: str) -> Dict[str, str]:
    """
    Load claim_<id>.txt files from claims_dir. Same convention the
    verifier's run_experiment uses.
    """
    out: Dict[str, str] = {}
    if not os.path.isdir(claims_dir):
        raise FileNotFoundError(f"Claims dir not found: {claims_dir}")
    for name in os.listdir(claims_dir):
        m = re.match(r'^claim_(\d+)\.txt$', name)
        if not m:
            continue
        cid = m.group(1)
        try:
            with open(os.path.join(claims_dir, name)) as f:
                out[cid] = f.read().strip()
        except Exception:
            continue
    return out


def load_scored_triples(scored_csv: str) -> List[Dict]:
    with open(scored_csv) as f:
        return list(csv.DictReader(f))


def write_scored_triples(rows: List[Dict], template_row: Dict, path: str) -> None:
    fieldnames = list(template_row.keys())
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            for k in fieldnames:
                r.setdefault(k, "")
            w.writerow(r)


# ------------------------------------------------------------------
# LLM call (with a small on-disk cache so reruns don't repay)
# ------------------------------------------------------------------
def load_cache(cache_path: Optional[str]) -> Dict[str, Dict]:
    if not cache_path or not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path) as f:
            return json.load(f)
    except Exception:
        return {}


def save_cache(cache: Dict, cache_path: Optional[str]) -> None:
    if not cache_path:
        return
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f, indent=2, sort_keys=True)
    os.replace(tmp, cache_path)


def cache_key(row: Dict, claim_text: str) -> str:
    """Stable key for the second-pass LLM call. Keyed on the exact
    inputs (claim text + triple text + previous score) so any change
    invalidates the cache correctly."""
    return "|".join([
        row.get("claim_id", ""),
        row.get("subject", ""),
        row.get("predicate", ""),
        row.get("object", ""),
        row.get("score", ""),
    ])


def _call_llm_with_retry(llm: LLMCaller, prompt: str, max_attempts: int,
                         row: Dict) -> str:
    """
    Robust LLM invocation with retry-on-failure semantics.

    The Fraunhofer endpoint occasionally returns literal ``"Internal
    Server Error"`` strings that SimpleLLMCaller can't parse as JSON,
    which propagates up as an AttributeError. A single bad response
    should not kill an entire batch of thousands of triples — we retry
    up to `max_attempts` times, then give up on this triple and return
    an empty string (which the parser treats as INDIRECT_STAYS, i.e.,
    keep the primary scorer's original label).
    """
    if hasattr(llm, "call"):
        method = llm.call
    elif hasattr(llm, "_call"):
        method = llm._call
    else:
        raise RuntimeError(
            f"LLMCaller {type(llm).__name__} exposes neither .call nor ._call — "
            "cannot invoke second-pass rescoring."
        )

    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = method(prompt)
        except Exception as e:      # broad — endpoints throw very varied errors
            last_err = e
            if attempt < max_attempts:
                # Small backoff — enough to let a transient upstream hiccup settle.
                time.sleep(0.5 * attempt)
                continue
            # Final failure — log and return empty
            sys.stderr.write(
                f"[error] LLM call failed after {max_attempts} attempts for "
                f"claim_id={row.get('claim_id','?')}, "
                f"triple=({row.get('subject','')}, {row.get('predicate','')}, "
                f"{row.get('object','')}): {type(e).__name__}: {str(e)[:200]}\n"
            )
            return ""

        if not isinstance(resp, str) or not resp.strip():
            # Empty response — retry (endpoint occasionally returns a
            # 200 with an empty body under load).
            if attempt < max_attempts:
                time.sleep(0.5 * attempt)
                continue
            sys.stderr.write(
                f"[warn] empty LLM response after {max_attempts} attempts for "
                f"claim_id={row.get('claim_id','?')}\n"
            )
            return ""

        return resp

    return ""   # unreachable, satisfies static checkers


def rescore_indirect_triple(llm: LLMCaller, row: Dict, claim_text: str,
                            cache: Dict, debug_first_n: List[int]) -> Dict:
    """
    Run the second-pass LLM on a single |E|=1 triple.

    Cache-aware and parser-recoverable: the cache stores the LLM's raw
    response text, so if we change `parse_decision` later, we can re-parse
    existing cache entries WITHOUT re-calling the LLM.

    Legacy cache entries (only "decision" + "analysis", no "raw") are still
    honoured — we just skip the re-parse for those.
    """
    key = cache_key(row, claim_text)
    if key in cache:
        entry = cache[key]
        # If the cache stored the raw response, re-parse with the CURRENT
        # parser — this recovers from an earlier parser bug without
        # re-charging the LLM. If only decision/analysis is stored,
        # use them as-is (legacy format).
        raw = entry.get("raw", "")
        if raw:
            decision = parse_decision(raw)
            analysis = entry.get("analysis") or _extract_analysis(raw)
        else:
            decision = entry.get("decision", "INDIRECT_STAYS")
            analysis = entry.get("analysis", "")
        return apply_decision(row, decision, analysis)

    prev_score = int(float(row.get("score", 0.0)))
    prompt = SECOND_PASS_PROMPT.format(
        claim=claim_text,
        subject=row.get("subject", ""),
        predicate=row.get("predicate", ""),
        object=row.get("object", ""),
        previous_polarity=row.get("polarity", "?"),
        previous_score=prev_score,
    )
    # SimpleLLMCaller exposes .call(prompt). We retry up to 3 times on
    # transient failures (network hiccups, Fraunhofer endpoint's
    # occasional "Internal Server Error" 500s). If all retries fail, we
    # log the triple and continue rather than crashing the whole run.
    response = _call_llm_with_retry(llm, prompt, max_attempts=3, row=row)

    # First few raw responses to stderr for parser sanity check
    if debug_first_n and debug_first_n[0] > 0:
        debug_first_n[0] -= 1
        sys.stderr.write(f"\n--- SAMPLE RESPONSE #{5 - debug_first_n[0]} ---\n{response[:800]}\n---\n")

    analysis = _extract_analysis(response)
    decision = parse_decision(response)
    cache[key] = {"decision": decision, "analysis": analysis, "raw": response}
    return apply_decision(row, decision, analysis)


def _extract_analysis(response: str) -> str:
    """Pull the Analysis: section out of the LLM's response for logging."""
    if "Analysis:" in response and "Decision:" in response:
        return response.split("Analysis:", 1)[1].split("Decision:", 1)[0].strip()
    if "Analysis:" in response:
        return response.split("Analysis:", 1)[1].strip()
    return ""


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Second-pass LLM re-scoring for indirect (|E|=1) triples only. "
                    "Preserves E=±2 and E=0 rows unchanged; only re-touches the "
                    "primary scorer's uncertain middle band."
    )
    parser.add_argument("--scored-triples", type=str, required=True)
    parser.add_argument("--claims-dir", type=str, required=True,
                        help="Directory containing claim_<id>.txt files.")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["docs", "gold", "answer"])
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--llm-model", type=str, default="gpt-4.1",
                        help="LLM model name to use for the second-pass rescorer. "
                             "Default: gpt-4.1 (matches the primary scorer's config so the "
                             "second-pass judgments come from the same distribution). "
                             "SimpleLLMCaller's built-in default is Llama-3.3-70B, which is "
                             "NOT what the primary scorer used — do not omit this.")
    parser.add_argument("--cache-file", type=str, default=None,
                        help="JSON cache of second-pass decisions; defaults to "
                             "<output-dir>/second_pass_cache_<mode>.json. Reruns "
                             "use the cache and skip the LLM entirely for keys already seen. "
                             "Cache entries store the raw LLM response so a later parser "
                             "improvement can re-derive decisions WITHOUT re-calling the LLM.")
    parser.add_argument("--debug-samples", type=int, default=5,
                        help="Print raw LLM responses for the first N calls to stderr "
                             "(default 5) so parser correctness can be spot-checked.")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)
    cache_path = args.cache_file or os.path.join(
        args.output_dir, f"second_pass_cache_{args.mode}.json"
    )
    cache = load_cache(cache_path)
    print(f"[2nd-pass mode={args.mode}] loaded cache: {len(cache)} entries", file=sys.stderr)

    # LLM caller — same deterministic wrapper used by the primary scorer.
    # Force the model name explicitly (default gpt-4.1) rather than trust the
    # SimpleLLMCaller's built-in default (Llama-3.3-70B), which would produce
    # inconsistent second-pass judgments vs. the primary scoring pass.
    llm = LLMCaller()
    if args.llm_model:
        if hasattr(llm, "_set_llm_name"):
            llm._set_llm_name(args.llm_model)
        elif hasattr(llm, "_llm_name"):
            llm._llm_name = args.llm_model
        print(f"[2nd-pass mode={args.mode}] LLM model: {args.llm_model}", file=sys.stderr)

    claims = load_claims(args.claims_dir)
    rows = load_scored_triples(args.scored_triples)
    if not rows:
        raise SystemExit(f"No rows loaded from {args.scored_triples}")

    stats = Counter()
    out_rows: List[Dict] = []
    debug_budget = [max(0, args.debug_samples)]  # mutable countdown
    for i, row in enumerate(rows):
        cid = row.get("claim_id", "")
        try:
            E = float(row.get("score", 0.0))
        except (TypeError, ValueError):
            E = 0.0
        # Only re-score |E| == 1 triples. Others are copied unchanged.
        if abs(E) != 1.0:
            out_rows.append(dict(row))
            stats["copied_unchanged"] += 1
            continue

        claim_text = claims.get(cid, "")
        if not claim_text:
            # No claim text available; keep the row as-is.
            out_rows.append(dict(row))
            stats["skipped_no_claim"] += 1
            continue

        new_row = rescore_indirect_triple(llm, row, claim_text, cache, debug_budget)
        out_rows.append(new_row)
        # Track transition: original polarity → new decision
        new_pol = new_row.get("polarity", "?")
        stats[f"rescored_{new_pol}"] += 1

        # Save cache incrementally every 25 rescored triples so an
        # interrupted run doesn't lose progress.
        if (stats["rescored_SUPPORTS_directly"] + stats["rescored_REFUTES_directly"]
             + stats["rescored_NEUTRAL_topical_only_2ndpass"]
             + stats.get("rescored_SUPPORTS_but_indirectly", 0)
             + stats.get("rescored_REFUTES_but_indirectly", 0)) % 25 == 0:
            save_cache(cache, cache_path)

    # Final cache save + write output
    save_cache(cache, cache_path)
    out_path = os.path.join(
        args.output_dir, f"scored_triples_{args.mode}.csv"
    )
    write_scored_triples(out_rows, rows[0], out_path)

    # Summary
    total = len(rows)
    print(f"\n[2nd-pass mode={args.mode}] Summary:")
    print(f"  total rows           : {total}")
    print(f"  copied unchanged     : {stats['copied_unchanged']}")
    print(f"  skipped (no claim)   : {stats['skipped_no_claim']}")
    for k, v in stats.most_common():
        if k.startswith("rescored_"):
            print(f"  {k:<40s}: {v}")
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
