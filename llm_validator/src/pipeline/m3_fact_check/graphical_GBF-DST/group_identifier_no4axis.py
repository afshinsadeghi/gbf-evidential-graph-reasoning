#!/usr/bin/env python3
"""
group_identifier_no4axis.py
---------------------------
ABLATION VERSION — identical to group_identifier.py BEFORE the 4-axis
integration (2026-07-16). Use this to compare H-GBF-DST compound
identification quality with and without the 4-axis features.

To run the ablation:

  # With 4-axis (current default — group_identifier.py)
  python3 run_hgbf_dst.py --scored-triples .../scored_triples_gold_4axis.csv ...
  # (group_identifier.py is imported automatically by run_hgbf_dst.py)

  # Without 4-axis (this file)
  # Temporarily swap the import in run_hgbf_dst.py:
  #   from group_identifier_no4axis import identify_groups, load_cache, save_cache
  # OR pass --scored-triples .../scored_triples_gold.csv (plain, no 4-axis columns)
  # and use a separate --cache-file so the two runs don't share cache entries.

Differences from group_identifier.py:
  - GROUP_ID_PROMPT: no 4-axis header, no axis-specific guidance
  - _format_triples_block: no axis annotation (E, W, polarity only)
  - cache_key: does NOT include 4-axis fields
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_M3   = os.path.abspath(os.path.join(_HERE, ".."))
if _M3 not in sys.path:
    sys.path.insert(0, _M3)
#try:
#    from simple_llm_caller_gpt import SimpleLLMCaller as LLMCaller  # noqa: E402
#except ImportError:
#    from simple_llm_caller import SimpleLLMCaller as LLMCaller       # noqa: E402


# ------------------------------------------------------------------
# Prompt — original version (no 4-axis axes)
# ------------------------------------------------------------------
GROUP_ID_PROMPT = """You are a fact-checker who evaluates whether GROUPS of KG triples jointly support or refute a claim through compositional reasoning. The per-triple scorer has already looked at each triple in isolation; your job is to find groups where the COMBINATION of triples carries evidence that no single triple carries alone.

CLAIM:
{claim}

RETRIEVED TRIPLES (numbered from 1). The per-triple scorer's E (score, -2..+2) and W (strength, 0..1) are shown; NEUTRAL triples (E=0) may still form informative compounds:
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

- "conjunction": Multiple facts must simultaneously hold (e.g., "X was CEO in 2010" needs "X CEO of Y" + "term includes 2010"). Score/strength reflect the joint claim.

- "chain": Transitive multi-hop derivation (e.g., "X grandmother of Y" from "X parent_of Z" + "Z parent_of Y"). The compound is only as strong as the weakest link.

- "temporal": A comparison between timestamps in different triples (e.g., "X was alive when Y happened" from "X died 2010" + "Y occurred 2005"). Also emit "temporal_relation" (before/after/during/overlaps) and "temporal_holds" (whether the comparison evaluates true).

- "aggregation": A count/sum/quantifier claim (e.g., "more than half voted yes"). Also emit "aggregation_threshold" (integer count needed).

- "negation_by_absence": The claim is REFUTED because the retrieved set has good coverage of the topic but no supporting triple. Only emit when there are several topical-but-non-supporting triples. Also emit "absence_topical_mass" (0-1, coverage strength).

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
# LLM invocation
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
                        f"[group_id_no4axis claim_id={claim_id}] LLM call OK "
                        f"({method_name}, attempt={attempt}, resp_len={len(resp)} chars)\n"
                    )
                return resp
            sys.stderr.write(
                f"[group_id_no4axis claim_id={claim_id}] LLM returned empty/non-string "
                f"response on attempt {attempt}/{max_attempts}\n"
            )
        except Exception as e:
            sys.stderr.write(
                f"[group_id_no4axis claim_id={claim_id}] LLM call raised on attempt "
                f"{attempt}/{max_attempts}: {type(e).__name__}: {str(e)[:400]}\n"
            )
            if attempt >= max_attempts:
                return ""
        time.sleep(0.5 * attempt)
    return ""


# ------------------------------------------------------------------
# JSON extraction
# ------------------------------------------------------------------
def extract_json(text: str) -> Optional[Dict]:
    if not text:
        return None
    cleaned = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text.strip(),
                     flags=re.MULTILINE | re.IGNORECASE)
    for candidate in (cleaned, text):
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            pass
    depth = 0
    start = -1
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                block = cleaned[start:i + 1]
                for cand in (block, re.sub(r',\s*([}\]])', r'\1', block)):
                    try:
                        return json.loads(cand)
                    except json.JSONDecodeError:
                        continue
                start = -1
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
    """Original cache key — does NOT include 4-axis fields.
    Identical to the pre-4-axis version of group_identifier.py."""
    sig_bits = []
    for t in triples:
        sig_bits.append(
            f'{t.get("subject","")}|{t.get("predicate","")}|{t.get("object","")}|'
            f'{t.get("score","")}|{t.get("strength","")}'
        )
    sig_bits.sort()
    h = hashlib.sha1("|".join(sig_bits).encode("utf-8")).hexdigest()[:16]
    return f"{claim_id}:{h}"


# ------------------------------------------------------------------
# Prompt formatting — original version (no 4-axis annotation)
# ------------------------------------------------------------------
def _format_triples_block(triples: List[Dict]) -> str:
    """Original format — E, W, polarity, reasoning only. No 4-axis fields."""
    lines = []
    for i, t in enumerate(triples, 1):
        s = t.get("subject", "").replace("_", " ")
        p = t.get("predicate", "").replace("_", " ")
        o = t.get("object", "").replace("_", " ")
        E = t.get("score", "")
        W = t.get("strength", "")
        pol = t.get("polarity", "")
        reason = (t.get("reasoning", "") or "").strip().replace("\n", " ")
        if len(reason) > 200:
            reason = reason[:200] + "..."
        lines.append(
            f"{i}. ({s}, {p}, {o})   [E={E}, W={W}, polarity={pol}]"
            + (f"\n     reasoning: {reason}" if reason else "")
        )
    return "\n".join(lines)


# ------------------------------------------------------------------
# Public entry point — same signature as group_identifier.py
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
    """Identify compound groups — original version without 4-axis features."""
    key = cache_key(claim_id, triples)
    if key in cache:
        return cache[key]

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
        sys.stderr.write(f"\n[group_id_no4axis claim_id={claim_id}] raw response:\n{raw[:1500]}\n---\n")
        debug_first_n[0] -= 1

    parsed = extract_json(raw) or {"compounds": [], "orphan_triple_ids": []}
    parsed = _validate_parsed(parsed, n_triples=len(triples_used))
    parsed["raw_response"] = raw

    cache[key] = parsed
    return parsed


# ------------------------------------------------------------------
# Validation
# ------------------------------------------------------------------
_VALID_TYPES = {"conjunction", "chain", "temporal", "aggregation", "negation_by_absence"}


def _validate_parsed(parsed: Dict, n_triples: int) -> Dict:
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
        try:
            comp_score = max(-2.0, min(2.0, float(c.get("score", 0.0))))
        except (TypeError, ValueError):
            comp_score = 0.0
        try:
            comp_strength = max(0.0, min(1.0, float(c.get("strength", 0.0))))
        except (TypeError, ValueError):
            comp_strength = 0.0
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
# CLI stub
# ------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim", type=str, required=True)
    parser.add_argument("--triples-json", type=str, required=True)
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
