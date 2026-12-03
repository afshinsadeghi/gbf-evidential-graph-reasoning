#!/usr/bin/env python3
"""
group_identifier.py
-------------------
LLM-based DAG constructor for Hierarchical GBF-DST.

For each claim, the identifier makes ONE LLM call whose input is
(claim, all retrieved triples with their primary-scorer polarity + reasoning),
and whose output is a small JSON structure describing compound
propositions:

    {
      "compounds": [
        {
          "type": "conjunction" | "chain" | "temporal" | "aggregation"
                  | "negation_by_absence",
          "children": [<triple_id>, ...],        # 1-based indices into the input
          "polarity_hint": "supports" | "refutes",
          "rationale": "1-2 sentences",
          "confidence": 0.0-1.0,
          "temporal_relation": "before" | "after" | "during" | "overlaps"  (optional),
          "temporal_holds": true | false                                    (optional),
          "aggregation_threshold": integer                                  (optional),
          "absence_topical_mass": 0.0-1.0                                   (optional)
        },
        ...
      ]
    }

Triples not referenced by any compound remain "orphan leaves" — they
contribute directly to the root Yager combination, exactly as in the
paper's flat GBF pipeline.

Design principles:

* ONE call per claim, NOT per triple. This is much cheaper than the
  primary scorer (which is per-triple) and keeps LLM budget low.

* Robust JSON parsing — the LLM might return markdown code fences or
  extra prose; we extract the first {...} JSON block and fall back to
  "no compounds" (empty DAG → flat Yager equivalent) if parsing fails.

* Aggressive caching keyed on (claim_id, sorted(triple_signatures)).
  Cache stores the raw LLM response so re-parsing after a prompt tweak
  is free.

* Compounds are ORDERED — later compounds may reference earlier ones
  (this is a DAG, not just a bipartite graph). The prompt tells the
  LLM this is optional to keep the common case simple.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

# Reuse the pipeline's LLM caller — same wrapper the primary scorer uses.
_HERE = os.path.dirname(os.path.abspath(__file__))
_M3   = os.path.abspath(os.path.join(_HERE, ".."))
if _M3 not in sys.path:
    sys.path.insert(0, _M3)
#try:
#    from simple_llm_caller_gpt import SimpleLLMCaller as LLMCaller  # noqa: E402
#except ImportError:
#    from simple_llm_caller import SimpleLLMCaller as LLMCaller       # noqa: E402


# ------------------------------------------------------------------
# Prompt
# ------------------------------------------------------------------
GROUP_ID_PROMPT = """You are a fact-checker who evaluates whether GROUPS of KG triples jointly support or refute a claim through compositional reasoning. The per-triple scorer has already looked at each triple in isolation; your job is to find groups where the COMBINATION of triples carries evidence that no single triple carries alone.

CLAIM:
{claim}

RETRIEVED TRIPLES (numbered from 1). Each triple shows:
  - E (polarity score, -2..+2) and W (strength, 0..1) from the primary scorer
  - direction: -1 (refuting) | 0 (neutral) | +1 (supporting)
  - directness: 0 (topical/silent) | 1 (indirect/implied) | 2 (explicit)
  - relevance: 0 (topical but silent on assertion) | 1 (partial) | 2 (exact match)
  - num_temp: "na" | "match" | "mismatch" | "partial"  (numeric/temporal comparison)

NEUTRAL triples (E=0) may still form informative compounds. Pay special attention to:
  - num_temp="mismatch" triples → natural children of a REFUTES compound (temporal/numeric contradiction)
  - directness=0 + relevance=2 triples → topical coverage without direct assertion → good negation_by_absence children
  - directness=1 triples → indirect evidence → good conjunction/chain children when combined
{triples_block}

You will look for GROUPS OF TRIPLES that together provide evidence beyond what any single triple provides. For each such group, emit a compound entry with:

  - "type"           one of: conjunction | chain | temporal | aggregation | negation_by_absence
  - "children"       list of 1-based triple indices from the numbered list above
  - "polarity_hint"  "supports" or "refutes" (which direction the group pushes)
  - "score"          the group's compositional E in [-2, +2]. Positive = supports, negative = refutes. Magnitude reflects strength.
  - "strength"       the group's compositional W in [0, 1]. Reflects how RELIABLE the joint evidence is; 0 = ignore, 1 = fully trust.
  - "rationale"      1-2 sentences explaining WHY these triples TOGETHER carry the evidence
  - "confidence"     0.0 to 1.0, your confidence that the group identification is correct at all

Types explained:

- "conjunction": Multiple facts must simultaneously hold (e.g., "X was CEO in 2010" needs "X CEO of Y" + "term includes 2010"). Score/strength reflect the joint claim. Prefer triples with directness≥1 as children.

- "chain": Transitive multi-hop derivation (e.g., "X grandmother of Y" from "X parent_of Z" + "Z parent_of Y"). The compound is only as strong as the weakest link.

- "temporal": A comparison between timestamps in different triples (e.g., "X was alive when Y happened" from "X died 2010" + "Y occurred 2005"). Also emit "temporal_relation" (before/after/during/overlaps) and "temporal_holds" (whether the comparison evaluates true). Triples with num_temp="mismatch" are strong candidates for temporal compounds with polarity_hint="refutes".

- "aggregation": A count/sum/quantifier claim (e.g., "more than half voted yes"). Also emit "aggregation_threshold" (integer count needed).

- "negation_by_absence": The claim is REFUTED because the retrieved set has good coverage of the topic but no supporting triple. Only emit when there are several topical-but-non-supporting triples (directness=0, relevance≥1). Also emit "absence_topical_mass" (0-1, coverage strength).

Also list "orphan" triples — those already carrying decisive individual evidence that should be combined via the standard per-triple pipeline rather than a group.

IMPORTANT: Emit a compound ONLY when the atomic per-triple scores clearly UNDERSTATE the joint evidence. If the triples are already-informative on their own (their individual E, W are strong), leave them as orphans — the standard pipeline handles them.

Output ONE JSON object, no markdown, no prose:

{{
  "compounds": [
    {{"type": "...", "children": [...], "polarity_hint": "...", "score": ..., "strength": ..., "rationale": "...", "confidence": ...}}
  ],
  "orphan_triple_ids": [...]
}}
"""


# ------------------------------------------------------------------
# LLM invocation (adapted from second_pass_indirect_rescorer)
# ------------------------------------------------------------------
def _call_llm_with_retry(llm, prompt: str, max_attempts: int = 3,
                         claim_id: str = "?", verbose: bool = False) -> str:
    if hasattr(llm, "call"):
        method = llm.call
        method_name = "call"
    elif hasattr(llm, "_call"):
        method = llm._call
        method_name = "_call"
    else:
        raise RuntimeError(
            f"LLMCaller {type(llm).__name__} exposes neither .call nor ._call"
        )
    for attempt in range(1, max_attempts + 1):
        try:
            resp = method(prompt)
            if isinstance(resp, str) and resp.strip():
                if verbose:
                    sys.stderr.write(
                        f"[group_id claim_id={claim_id}] LLM call OK "
                        f"({method_name}, attempt={attempt}, "
                        f"resp_len={len(resp)} chars)\n"
                    )
                return resp
            # Empty but non-exceptional response — log so we know it wasn't a crash
            sys.stderr.write(
                f"[group_id claim_id={claim_id}] LLM returned empty/non-string "
                f"response on attempt {attempt}/{max_attempts} "
                f"(type={type(resp).__name__}, "
                f"value_head={repr(resp)[:120] if resp is not None else 'None'})\n"
            )
        except Exception as e:
            # Surface the exception even on non-final attempts so silent
            # failures don't hide themselves behind the retry loop.
            sys.stderr.write(
                f"[group_id claim_id={claim_id}] LLM call raised on attempt "
                f"{attempt}/{max_attempts}: {type(e).__name__}: {str(e)[:400]}\n"
            )
            if attempt >= max_attempts:
                return ""
        time.sleep(0.5 * attempt)
    return ""


# ------------------------------------------------------------------
# JSON extraction — robust to markdown fences and prose wrapping
# ------------------------------------------------------------------
_JSON_BLOCK = re.compile(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', re.DOTALL)


def extract_json(text: str) -> Optional[Dict]:
    """Pull the first well-formed JSON object out of the LLM response.

    Handles: markdown code fences, prose before/after the JSON, minor
    formatting drift like trailing commas, and LaTeX-style brace escapes
    (e.g. Llama-3.3 sometimes wraps output in $\\boxed{\\{ ... \\}}$).
    """
    if not text:
        return None
    # Strip common markdown fences
    cleaned = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text.strip(),
                     flags=re.MULTILINE | re.IGNORECASE)
    # LaTeX-normalized variant: strip $\boxed{...}$ wrappers and unescape
    # \{ / \} that some Llama outputs emit around the JSON payload.
    latex_stripped = re.sub(r'\$?\\?boxed\s*\{', '', cleaned)
    latex_stripped = latex_stripped.replace('\\{', '{').replace('\\}', '}')
    # Also strip stray $ symbols left over from math-mode wrappers, but
    # keep $ inside string literals — a conservative approach is to only
    # strip $ that sits next to a brace or at line boundaries.
    latex_stripped = re.sub(r'\$\s*([{}])', r'\1', latex_stripped)
    latex_stripped = re.sub(r'([{}])\s*\$', r'\1', latex_stripped)
    # Try direct parse on both variants
    for candidate in (cleaned, latex_stripped, text):
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            pass
    # Fallback: find outermost {...} on both variants via brace balance.
    # We reject empty {} results because LaTeX-stripping can leave stray
    # empty braces early in the text; the useful payload is later.
    def _valid_result(d):
        return isinstance(d, dict) and (
            "compounds" in d or "orphan_triple_ids" in d)

    for scan_text in (cleaned, latex_stripped):
        depth = 0
        start = -1
        for i, ch in enumerate(scan_text):
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start >= 0:
                    block = scan_text[start:i + 1]
                    for cand in (block, re.sub(r',\s*([}\]])', r'\1', block)):
                        try:
                            parsed = json.loads(cand)
                            if _valid_result(parsed):
                                return parsed
                        except json.JSONDecodeError:
                            continue
                    start = -1
    # Last-ditch: some Llama LaTeX-wrap variants strip the outer braces
    # entirely, leaving bare key-value lines. Reconstruct if we see the
    # expected top-level keys as bare pairs.
    if '"compounds"' in latex_stripped and '{' not in latex_stripped:
        try:
            return json.loads('{' + latex_stripped.strip().rstrip(',') + '}')
        except json.JSONDecodeError:
            pass
    # Also try reconstructing on latex_stripped even if there's a stray brace
    if '"compounds"' in latex_stripped:
        # Extract just the "compounds": ... "orphan_triple_ids": ... segments
        m = re.search(r'"compounds"\s*:\s*(\[[^\]]*\])', latex_stripped)
        m2 = re.search(r'"orphan_triple_ids"\s*:\s*(\[[^\]]*\])', latex_stripped)
        if m or m2:
            try:
                parts = []
                if m: parts.append(f'"compounds": {m.group(1)}')
                if m2: parts.append(f'"orphan_triple_ids": {m2.group(1)}')
                return json.loads('{' + ', '.join(parts) + '}')
            except json.JSONDecodeError:
                pass
    return None


# ------------------------------------------------------------------
# Cache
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


def cache_key(claim_id: str, triples: List[Dict]) -> str:
    """Stable key: hash of the sorted triple signatures + claim_id.

    Includes the 4-axis fields (direction, directness, relevance, numeric_temporal)
    when present, so a run with 4-axis scores gets a DIFFERENT cache entry from a
    plain (E, W)-only run on the same triples. This prevents stale cache hits when
    you upgrade from plain scored_triples_{mode}.csv to the 4-axis variant.
    """
    sig_bits = []
    for t in triples:
        sig_bits.append(
            f'{t.get("subject","")}|{t.get("predicate","")}|{t.get("object","")}|'
            f'{t.get("score","")}|{t.get("strength","")}|'
            f'{t.get("direction","_")}|{t.get("directness","_")}|'
            f'{t.get("relevance","_")}|{t.get("numeric_temporal","_")}'
        )
    sig_bits.sort()
    h = hashlib.sha1("|".join(sig_bits).encode("utf-8")).hexdigest()[:16]
    return f"{claim_id}:{h}"


# ------------------------------------------------------------------
# Prompt formatting
# ------------------------------------------------------------------
def _format_triples_block(triples: List[Dict]) -> str:
    """Format triples with 1-based indices, polarity + reasoning + 4-axis scores if available.

    4-axis fields (direction, directness, relevance, numeric_temporal) are included when
    present — they come from four_axis_triple_scorer.py and are absent in plain
    scored_triples_{mode}.csv runs. The prompt header already explains the axes, so
    the LLM knows how to interpret them even when only some triples have them.
    """
    lines = []
    for i, t in enumerate(triples, 1):
        s = t.get("subject", "").replace("_", " ")
        p = t.get("predicate", "").replace("_", " ")
        o = t.get("object", "").replace("_", " ")
        E = t.get("score", "")
        W = t.get("strength", "")
        pol = t.get("polarity", "")

        # 4-axis fields — present only when the 4-axis scorer has been run
        direction    = t.get("direction",         None)
        directness   = t.get("directness",        None)
        relevance    = t.get("relevance",         None)
        num_temp     = t.get("numeric_temporal",  None)

        reason = (t.get("reasoning", "") or "").strip().replace("\n", " ")
        if len(reason) > 200:
            reason = reason[:200] + "..."

        # Build the axis annotation string — omit entirely if no 4-axis data
        axis_parts = []
        if direction    is not None: axis_parts.append(f"dir={direction}")
        if directness   is not None: axis_parts.append(f"dness={directness}")
        if relevance    is not None: axis_parts.append(f"rel={relevance}")
        if num_temp     is not None: axis_parts.append(f"num_temp={num_temp}")
        axis_str = (", " + ", ".join(axis_parts)) if axis_parts else ""

        lines.append(
            f"{i}. ({s}, {p}, {o})   [E={E}, W={W}, polarity={pol}{axis_str}]"
            + (f"\n     reasoning: {reason}" if reason else "")
        )
    return "\n".join(lines)


# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------
def identify_groups(
    llm,
    claim_id: str,
    claim_text: str,
    triples: List[Dict],
    cache: Dict[str, Dict],
    max_triples_in_prompt: int = 30,
    debug_first_n: Optional[List[int]] = None,
) -> Dict:
    """
    Identify compound groups for one claim.

    Args:
        llm             : an initialised LLMCaller
        claim_id        : claim identifier
        claim_text      : the claim's natural-language text
        triples         : list of triple dicts with fields
                          {subject, predicate, object, score (E), strength (W),
                           polarity, reasoning}
        cache           : mutable dict for cache; caller persists to disk
        max_triples_in_prompt : cap prompt size — beyond this, we sample by
                          top-|E|·W (biases toward polar triples)
        debug_first_n   : [remaining_budget]; if positive, print raw response

    Returns:
        {"compounds": [<dict>, ...], "orphan_triple_ids": [<int>, ...],
         "raw_response": "..."}
    """
    key = cache_key(claim_id, triples)
    if key in cache:
        # Legacy entries stored under "parsed"; new ones store "parsed" + "raw"
        return cache[key]

    # Sample top-|E|·W if too many triples (keeps prompt bounded)
    if len(triples) > max_triples_in_prompt:
        def keymass(t):
            try:
                return abs(float(t.get("score", 0.0))) * float(t.get("strength", 0.0))
            except (TypeError, ValueError):
                return 0.0
        triples_used = sorted(triples, key=keymass, reverse=True)[:max_triples_in_prompt]
    else:
        triples_used = list(triples)

    prompt = GROUP_ID_PROMPT.format(
        claim=claim_text,
        triples_block=_format_triples_block(triples_used),
    )
    raw = _call_llm_with_retry(llm, prompt, max_attempts=3, claim_id=claim_id)

    if debug_first_n and debug_first_n[0] > 0:
        sys.stderr.write(f"\n[group_id claim_id={claim_id}] raw response:\n{raw[:1500]}\n---\n")
        debug_first_n[0] -= 1

    parsed = extract_json(raw)
    # Normalize LLM output shape. GPT-4.1/Gemma follow the requested schema
    # {"compounds": [...], "orphan_triple_ids": [...]}. Llama sometimes emits a
    # bare JSON array of compound objects instead; treat that as the compounds
    # list. Any other shape (None, string, empty) becomes the empty structure.
    if isinstance(parsed, list):
        parsed = {"compounds": parsed, "orphan_triple_ids": []}
    elif not isinstance(parsed, dict) or not parsed:
        parsed = {"compounds": [], "orphan_triple_ids": []}
    # Validate and clean the parsed structure
    parsed = _validate_parsed(parsed, n_triples=len(triples_used))
    parsed["raw_response"] = raw

    cache[key] = parsed
    return parsed


# ------------------------------------------------------------------
# Validation — reject malformed compounds so downstream code is safe
# ------------------------------------------------------------------
_VALID_TYPES = {"conjunction", "chain", "temporal", "aggregation", "negation_by_absence"}


def _validate_parsed(parsed: Dict, n_triples: int) -> Dict:
    """Filter out malformed compound entries and clamp numeric fields."""
    out_compounds: List[Dict] = []
    for c in parsed.get("compounds", []) or []:
        if not isinstance(c, dict):
            continue
        ctype = c.get("type", "").strip().lower()
        if ctype not in _VALID_TYPES:
            continue
        children = c.get("children") or []
        if not isinstance(children, list) or not children:
            continue
        # Coerce to int and clamp to valid range
        try:
            children = [int(x) for x in children if 1 <= int(x) <= n_triples]
        except (TypeError, ValueError):
            continue
        if not children:
            continue
        polarity_hint = str(c.get("polarity_hint", "supports")).lower().strip()
        if polarity_hint not in ("supports", "refutes"):
            polarity_hint = "supports"
        confidence = c.get("confidence", 1.0)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 1.0
        # LLM-emitted compositional score (E, W) for the compound.
        # Defaults: 0 mass if absent, so a poorly-formed compound with no
        # score carries no polar mass and contributes nothing to Yager.
        try:
            comp_score = max(-2.0, min(2.0, float(c.get("score", 0.0))))
        except (TypeError, ValueError):
            comp_score = 0.0
        try:
            comp_strength = max(0.0, min(1.0, float(c.get("strength", 0.0))))
        except (TypeError, ValueError):
            comp_strength = 0.0
        # Flip sign if polarity_hint contradicts the emitted score
        if polarity_hint == "refutes" and comp_score > 0:
            comp_score = -abs(comp_score)
        elif polarity_hint == "supports" and comp_score < 0:
            comp_score = abs(comp_score)
        clean = {
            "type": ctype,
            "children": children,
            "polarity_hint": polarity_hint,
            "rationale": str(c.get("rationale", ""))[:400],
            "confidence": confidence,
            "score":    comp_score,
            "strength": comp_strength,
        }
        if ctype == "temporal":
            clean["temporal_relation"] = str(c.get("temporal_relation", "before"))
            clean["temporal_holds"] = bool(c.get("temporal_holds", True))
        if ctype == "aggregation":
            try:
                clean["aggregation_threshold"] = max(1, int(c.get("aggregation_threshold", 1)))
            except (TypeError, ValueError):
                clean["aggregation_threshold"] = 1
        if ctype == "negation_by_absence":
            try:
                clean["absence_topical_mass"] = max(0.0, min(1.0, float(
                    c.get("absence_topical_mass", 0.5))))
            except (TypeError, ValueError):
                clean["absence_topical_mass"] = 0.5
        out_compounds.append(clean)

    orphans = parsed.get("orphan_triple_ids") or []
    if isinstance(orphans, list):
        try:
            orphans = sorted({int(x) for x in orphans if 1 <= int(x) <= n_triples})
        except (TypeError, ValueError):
            orphans = []
    else:
        orphans = []

    return {"compounds": out_compounds, "orphan_triple_ids": orphans}


# ------------------------------------------------------------------
# CLI stub — invoked by run_hgbf_dst.py, but usable standalone for testing
# ------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim", type=str, required=True)
    parser.add_argument("--triples-json", type=str, required=True,
                        help="Path to JSON file with list of triple dicts")
    parser.add_argument("--llm-model", type=str, default="gpt-4.1")
    args = parser.parse_args()

        # Load LLM
    if args.llm_model == "gpt-4.1":
        from simple_llm_caller_gpt import SimpleLLMCaller as LLMCaller
    elif args.llm_model == "Gemma-4-26B-A4B-IT" or args.llm_model == "gemma":
        from simple_llm_caller_gemma import SimpleLLMCaller as LLMCaller
    elif args.llm_model == "Qwen3.5-35B-A3B-fp8" or args.llm_model == "qwen":
        from simple_llm_caller_qwen import SimpleLLMCaller as LLMCaller
    elif args.llm_model == "llama-3.3-70b-instruct-awq" or args.llm_model == "lamma":
        from simple_llm_caller_lamma import SimpleLLMCaller as LLMCaller
    
    llm = LLMCaller()
    if hasattr(llm, "_set_llm_name"):
        llm._set_llm_name(args.llm_model)
    triples = json.load(open(args.triples_json))
    cache: Dict = {}
    result = identify_groups(llm, "test", args.claim, triples, cache,
                             debug_first_n=[1])
    print(json.dumps(result, indent=2))
