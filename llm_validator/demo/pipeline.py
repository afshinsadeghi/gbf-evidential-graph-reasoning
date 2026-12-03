"""
demo/pipeline.py — thin wrapper around the project's evidential-graph reasoner.

This module does NOT contain any pipeline logic. It only:
  1. Points sys.path at the project so imports resolve.
  2. Instantiates the project's LLMCaller and Qwen retriever.
  3. Calls the project's pipeline in the same order as the paper:
       extract_triple           (claim  → claim KG)
       extract_triple           (evidence → evidence KG)
       m2 retrieve              (semantic entity matching at τ, default 0.60)
       m2 extend_by_one_hop
       m2 steiner_tree_clustering
       primary polarity/strength scorer   (per-triple E, W for L2 BBA)
       group_identifier_no4axis (compound patterns — no 4-axis features)
       build_dag + EvidentialDAG.evaluate
  4. Caches intermediate LLM results under demo/cache/ so repeated queries skip
     network calls.

Nothing else. Every claim about masses, verdicts, compound types, or discount
operators is produced by the underlying project code.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ------------------------------------------------------------------
# Bootstrap sys.path so `from llm_validator.src.pipeline...` resolves
# ------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # <repo>/demo/
REPO = HERE.parent                              # <repo>/
_PROJECT_PARENT = REPO.parent                   # parent of <repo>

for p in (str(REPO),
          str(_PROJECT_PARENT),
          str(REPO / "src/pipeline/m2_graph_context_reasoning"),
          str(REPO / "src/pipeline/m3_fact_check"),
          str(REPO / "src/pipeline/m3_fact_check/graphical_GBF-DST")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Cache lives inside demo/, per the user's requirement
CACHE_DIR = HERE / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Retrieval singleton — the Qwen embedding model is expensive to load,
# so we keep the retriever alive across requests within one process.
# ------------------------------------------------------------------
_RETRIEVER = None
_EXTRACTOR = None


def _import_project():
    """Import project modules lazily so importing demo.pipeline doesn't fire
    LLM constructors before we actually run a query."""
    from llm_validator.src.pipeline.m1_kg_extraction.utilty.extract_triple \
        import extract_triple as _ExtractTriple
    from src.pipeline.m2_graph_context_reasoning.s2_reason_related_triples_kg_and_claim \
        import retrieve_related_kg_triples as _Retriever
    # no-4axis variant, per the current deployed configuration
    from group_identifier_no4axis import identify_groups as _identify_groups
    from run_hgbf_dst import build_dag as _build_dag
    return {
        "ExtractTriple":   _ExtractTriple,
        "Retriever":       _Retriever,
        "identify_groups": _identify_groups,
        "build_dag":       _build_dag,
    }


def _get_extractor(proj):
    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = proj["ExtractTriple"]()
    return _EXTRACTOR


def _get_retriever(proj, tau: float):
    global _RETRIEVER
    if _RETRIEVER is None or abs(_RETRIEVER.embedd_threshold - tau) > 1e-6:
        _RETRIEVER = proj["Retriever"](embedd_threshold=tau)
    return _RETRIEVER


# ------------------------------------------------------------------
# Cache helpers
# ------------------------------------------------------------------
def _query_hash(evidence: str, claim: str, tau: float) -> str:
    key = f"{evidence}||{claim}||tau={tau:.3f}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _cache_path(qhash: str) -> Path:
    return CACHE_DIR / f"{qhash}.json"


def _load_cache(qhash: str) -> Dict[str, Any]:
    p = _cache_path(qhash)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(qhash: str, blob: Dict[str, Any]) -> None:
    _cache_path(qhash).write_text(json.dumps(blob, indent=2, default=str))


# ------------------------------------------------------------------
# Primary polarity/strength scorer — reproduces the project's per-triple
# scoring by invoking the project's kg_comparison_verifier prompt on a
# single triple. Aligns the demo with the paper's L2 BBA construction.
# ------------------------------------------------------------------
_PRIMARY_PROMPT = """You are an expert at evaluating evidence for claims. Your task is to determine if a knowledge graph triple supports or refutes a claim.

Claim: {claim}

Triple: ({subject}, {predicate}, {object})

Analyze whether the triple supports or refutes the claim. Classify it as one of:
- SUPPORTS_directly: direct evidence strongly supporting the claim (polarity score: 2)
- SUPPORTS_but_indirectly: indirect evidence partially supporting the claim (polarity score: 1)
- NEUTRAL: neither supports nor refutes (polarity score: 0)
- REFUTES_but_indirectly: indirect evidence partially refuting the claim (polarity score: -1)
- REFUTES_directly: direct evidence strongly refuting the claim (polarity score: -2)
Also provide a strength between 0 and 1 (1 = very strongly, 0 = weakly).

Format your response as:
Classification: [CLASSIFICATION]
Score: [SCORE]
Strength: [STRENGTH]
Reasoning: [short rationale]
"""


def _score_triple_primary(llm, claim: str, s: str, p: str, o: str) -> Dict[str, Any]:
    prompt = _PRIMARY_PROMPT.format(claim=claim, subject=s, predicate=p, object=o)
    response = llm._call(prompt) if hasattr(llm, "_call") else llm.call(prompt)
    cls  = re.search(r"Classification:\s*([A-Z_]+)", response)
    scr  = re.search(r"Score:\s*(-?\d+(?:\.\d+)?)", response)
    stg  = re.search(r"Strength:\s*(\d+(?:\.\d+)?)", response)
    rsn  = re.search(r"Reasoning:\s*(.+)", response, flags=re.DOTALL)
    return {
        "polarity":  cls.group(1) if cls else "NEUTRAL",
        "score":     float(scr.group(1)) if scr else 0.0,
        "strength":  float(stg.group(1)) if stg else 0.5,
        "reasoning": (rsn.group(1).strip()[:400]) if rsn else "",
    }


# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------
def check_claim(evidence: str, claim: str,
                tau: float = 0.60,
                use_cache: bool = True,
                verbose: bool = False) -> Dict[str, Any]:
    """
    Run the full paper pipeline on (evidence, claim), τ configurable
    (default 0.60, matching the deployed setting).

    Returns a dict with:
      verdict, mass{m_C,m_R,m_theta}, claim_triples, evidence_triples,
      matched_triples, pruned_triples (after Steiner), triples (scored),
      compounds, orphan_triple_ids, retrieval{tau, n_claim, n_evidence,
      n_matched, n_pruned}, cached.
    """
    qhash = _query_hash(evidence, claim, tau)
    if use_cache:
        cached = _load_cache(qhash)
        if cached and "verdict" in cached:
            cached["cached"] = True
            return cached

    proj = _import_project()
    extractor = _get_extractor(proj)
    retriever = _get_retriever(proj, tau)
    llm = extractor.llm

    # ── 1. Extract claim KG ─────────────────────────────────────────────
    claim_triples_set, claim_entities, _ = \
        extractor.extract_and_return_entites_and_triples(text=claim)
    claim_triples = [(s, p, o) for (s, p, o) in claim_triples_set]
    if verbose:
        print(f"[claim-KG] {len(claim_triples)} triples")

    # ── 2. Extract evidence KG ──────────────────────────────────────────
    ev_triples_set, ev_entities, _ = \
        extractor.extract_and_return_entites_and_triples(text=evidence)
    evidence_triples = [(s, p, o) for (s, p, o) in ev_triples_set]
    if verbose:
        print(f"[evidence-KG] {len(evidence_triples)} triples")

    # If either KG is empty, fall through with the (possibly empty) evidence pool
    if not claim_triples or not evidence_triples:
        matched_triples: List[Tuple[str, str, str]] = []
        matched_entities: set = set()
        pruned_triples = evidence_triples[:]
    else:
        # ── 3. Semantic entity matching at τ (Qwen cosine) ──────────────
        matched_triples, matched_entities = \
            retriever.get_related_triples_by_text_embedd_match_entities(
                claim_triples, evidence_triples, {})
        if verbose:
            print(f"[match τ={tau}] {len(matched_triples)} triples, "
                  f"{len(matched_entities)} entities")

        # ── 4. One-hop extension (evidence pool for Steiner) ────────────
        extended = retriever.extended_by_one_hop(list(matched_triples),
                                                 evidence_triples)

        # ── 5. Steiner-tree clustering (prunes to relevant subgraph) ────
        pruned_triples = retriever.steiner_tree_clustering(
            matched_triples, extended, matched_entities)
        if not pruned_triples:
            pruned_triples = list(matched_triples)
        if verbose:
            print(f"[steiner] {len(pruned_triples)} triples after pruning")

    # Convert pruned tuples → dicts the scorer / DAG expect
    triples: List[Dict[str, Any]] = [
        {"subject": t[0], "predicate": t[1], "object": t[2]}
        for t in pruned_triples
    ]

    # ── 6. Primary polarity/strength per triple (produces E, W for L2 BBA)
    for t in triples:
        t.update(_score_triple_primary(llm, claim,
                                       t["subject"], t["predicate"], t["object"]))
    if verbose:
        print(f"[score] primary scoring done ({len(triples)} triples)")

    # ── 7. Group identification (compound patterns, no-4axis variant) ───
    gi_cache: Dict[str, Dict] = {}
    gir = proj["identify_groups"](
        llm=llm, claim_id=qhash, claim_text=claim,
        triples=triples, cache=gi_cache,
    )
    if verbose:
        print(f"[groups] {len(gir.get('compounds', []))} compounds")

    # ── 8. Build DAG and evaluate ───────────────────────────────────────
    dag = proj["build_dag"](qhash, claim, triples, gir)
    verdict, mass = dag.evaluate(nei_gamma=1.0, root_topk=0)
    if verbose:
        print(f"[verdict] {verdict}   mass={mass}")

    result = {
        "verdict": verdict,
        "mass": mass,
        "claim_triples":    [list(t) for t in claim_triples],
        "evidence_triples": [list(t) for t in evidence_triples],
        "matched_triples":  [list(t) for t in matched_triples],
        "pruned_triples":   [list(t) for t in pruned_triples],
        "triples": triples,
        "compounds": gir.get("compounds", []),
        "orphan_triple_ids": gir.get("orphan_triple_ids", []),
        "retrieval": {"tau": tau,
                      "n_claim": len(claim_triples),
                      "n_evidence": len(evidence_triples),
                      "n_matched": len(matched_triples),
                      "n_pruned": len(pruned_triples)},
        "claim": claim, "evidence": evidence,
        "cached": False,
    }
    _save_cache(qhash, result)
    return result


# ------------------------------------------------------------------
# Presentation helpers (no reasoning, only formatting)
# ------------------------------------------------------------------
def verdict_label(v: str) -> str:
    if "REJECT" in v.upper() and "CONFIRM" not in v.upper(): return "REJECTED"
    if "CONFIRM" in v.upper() and "REJECT" not in v.upper(): return "CONFIRMED"
    return "INSUFFICIENT / CONFLICTING"


def format_result(r: Dict[str, Any]) -> str:
    ret = r.get("retrieval", {})
    lines = [
        "─" * 60,
        f"Verdict : {verdict_label(r['verdict'])}",
        f"Mass    : m(C)={r['mass'].get('m_C', 0):.3f}  "
                  f"m(R)={r['mass'].get('m_R', 0):.3f}  "
                  f"m(Θ)={r['mass'].get('m_theta', 0):.3f}",
        f"Retrieval: τ={ret.get('tau', 0)}  "
                  f"claim={ret.get('n_claim', 0)} evi={ret.get('n_evidence', 0)}  "
                  f"matched={ret.get('n_matched', 0)} pruned={ret.get('n_pruned', 0)}",
        f"Compounds: {len(r.get('compounds', []))}   "
                  f"Cached: {r.get('cached', False)}",
        "─" * 60,
    ]
    for i, t in enumerate(r.get("triples", []), 1):
        lines.append(
            f"  [{i:>2}] E={t.get('score', 0):+g}  W={t.get('strength', 0):.2f}  "
            f"pol={t.get('polarity', '')[:24]:<24}  "
            f"({t.get('subject', '')}, {t.get('predicate', '')}, "
            f"{t.get('object', '')})"
        )
    if r.get("compounds"):
        lines.append("Compounds:")
        for c in r["compounds"]:
            lines.append(
                f"  · {c.get('type', '?'):<20} "
                f"children={c.get('children', [])}  "
                f"E={c.get('score', 0):+g}  W={c.get('strength', 0):.2f}  "
                f"γ={c.get('confidence', 0):.2f}  →  "
                f"{c.get('polarity_hint', '')}"
            )
    if r.get("note"):
        lines.append(f"Note: {r['note']}")
    return "\n".join(lines)
