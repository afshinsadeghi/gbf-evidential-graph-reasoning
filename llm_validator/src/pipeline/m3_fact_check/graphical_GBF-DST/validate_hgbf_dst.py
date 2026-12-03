#!/usr/bin/env python3
"""
validate_hgbf_dst.py
--------------------
Small validation script: runs H-GBF-DST on the FIRST 20 gold claims of
the AVeriTeC eval set, prints the constructed DAG for each, and shows
side-by-side comparison against the paper's flat GBF verdict.

Intended for quick sanity checks BEFORE launching the full run — verify:
  1. The LLM's group identification returns non-empty / sensible groups
  2. The DAG evaluation completes without errors
  3. The verdicts don't degrade wildly vs. the flat baseline

Usage:
    python3 validate_hgbf_dst.py                       # gold, 20 claims
    python3 validate_hgbf_dst.py --mode docs           # different mode
    python3 validate_hgbf_dst.py --max-claims 5        # even smaller run
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from datetime import datetime

# Path setup
_HERE = os.path.dirname(os.path.abspath(__file__))
_M3   = os.path.abspath(os.path.join(_HERE, ".."))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
if _HERE not in sys.path: sys.path.insert(0, _HERE)
if _M3 not in sys.path:   sys.path.insert(0, _M3)

from hgbf_dst import (   # noqa: E402
    EvidentialDAG, TripleLeaf, CompoundNode, NEI, yager, decide,
)
from group_identifier import (   # noqa: E402
    identify_groups, load_cache, save_cache, LLMCaller,
)
from run_hgbf_dst import (   # noqa: E402
    load_scored, load_gbf, load_claims, build_dag,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="gold",
                        choices=["docs", "gold", "answer"])
    parser.add_argument("--max-claims", type=int, default=20)
    parser.add_argument("--llm-model", type=str, default="gpt-4.1")
    parser.add_argument("--scored-triples", type=str, default=None)
    parser.add_argument("--gbf-csv",        type=str, default=None)
    parser.add_argument("--claims-dir",     type=str, default=None)
    parser.add_argument("--output-dir",     type=str, default=None)
    parser.add_argument("--debug-samples",  type=int, default=3,
                        help="Print first N raw LLM responses to stderr")
    parser.add_argument("--clear-cache",    action="store_true",
                        help="Delete the LLM group-id cache before running "
                             "(needed after cache was populated with empty responses)")
    args = parser.parse_args()

    # Sensible defaults
    scored_default = os.path.join(_REPO, "results",
                                  "scores_averitec_baseline_rescored_indirect",
                                  args.mode, f"scored_triples_{args.mode}.csv")
    gbf_root = os.path.join(_REPO, "results", "scores_averitec_v2", "gpt_dst_fresh")
    scored_path = args.scored_triples or scored_default
    gbf_csv = args.gbf_csv
    if gbf_csv is None:
        cands = sorted([os.path.join(gbf_root, f) for f in os.listdir(gbf_root)
                        if f.startswith(f"kg_comparison_result_{args.mode}_dst_")
                        and f.endswith(".csv")], reverse=True)
        gbf_csv = cands[0] if cands else None
    claims_dir  = args.claims_dir or os.path.join(_REPO, "data", "kg_extraction_all_v2")
    output_dir  = args.output_dir or os.path.join(_REPO, "results", "graphical_GBF-DST",
                                                  f"{args.mode}_validation")
    os.makedirs(output_dir, exist_ok=True)

    for p, tag in [(scored_path, "scored"), (gbf_csv, "gbf"), (claims_dir, "claims-dir")]:
        if not p or not os.path.exists(p):
            print(f"[validate] missing {tag}: {p}", file=sys.stderr)
            sys.exit(2)

    # Load
    scored = load_scored(scored_path)
    gbf    = load_gbf(gbf_csv)
    claims = load_claims(claims_dir)

    # LLM
    llm = LLMCaller()
    if hasattr(llm, "_set_llm_name"):
        llm._set_llm_name(args.llm_model)

    # ---- Smoke test: verify the LLM actually responds before the loop.
    # This surfaces API / model-name / server errors immediately rather
    # than letting them get silently swallowed inside the retry loop.
    print("\n" + "=" * 80)
    print("SMOKE TEST — verifying LLM caller works before starting validation")
    print(f"  model:  {getattr(llm, '_llm_name', '?')}")
    print(f"  method: {'call' if hasattr(llm, 'call') else ('_call' if hasattr(llm, '_call') else 'NONE')}")
    smoke_prompt = 'Respond with the JSON object: {"status": "ok", "test": true} and nothing else.'
    print(f"  prompt: {smoke_prompt}")
    try:
        smoke_method = llm.call if hasattr(llm, "call") else llm._call
        smoke_resp = smoke_method(smoke_prompt)
        print(f"  response type: {type(smoke_resp).__name__}")
        print(f"  response repr (first 500 chars): {repr(smoke_resp)[:500]}")
        if not smoke_resp or not str(smoke_resp).strip():
            print("  !!! LLM RETURNED EMPTY/FALSY VALUE — the group identifier will fail with the same error.")
            print("  !!! Fix the LLM caller before proceeding. Common causes:")
            print("      - Wrong endpoint URL or model name")
            print("      - Missing API key / bad auth")
            print("      - Prompt too long for the model context")
            print("      - Server temporarily down (check your LLM endpoint)")
    except Exception as e:
        import traceback
        print(f"  !!! LLM RAISED: {type(e).__name__}: {e}")
        print("  Traceback:")
        traceback.print_exc()
        print("\n  The LLM caller is broken; group identification cannot run.")
        sys.exit(2)
    print("=" * 80 + "\n")

    cache_path = os.path.join(output_dir, f"group_id_cache_{args.mode}_validation.json")
    if args.clear_cache and os.path.exists(cache_path):
        os.remove(cache_path)
        print(f"[validate] cleared cache: {cache_path}")
    cache = load_cache(cache_path)

    # First N valid claim_ids
    claim_ids = [r["claim_id"] for r in gbf
                 if r.get("human_verdict") not in ("", "ERROR")]
    claim_ids = claim_ids[:args.max_claims]
    gbf_by_cid = {r["claim_id"]: r for r in gbf}

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(output_dir, f"validation_{args.mode}_{ts}.txt")
    log = open(log_path, "w")

    def dual(s: str = ""):
        print(s)
        log.write(s + "\n")

    dual(f"H-GBF-DST validation run  —  mode={args.mode}  —  {len(claim_ids)} claims\n")
    dual(f"  scored-triples: {scored_path}")
    dual(f"  gbf-csv:        {gbf_csv}")
    dual(f"  claims-dir:     {claims_dir}")
    dual(f"  LLM model:      {args.llm_model}")
    dual("=" * 80)

    debug_budget = [args.debug_samples]  # print first N raw LLM responses
    n_hgbf_correct_pure = n_hgbf_correct_hyb = 0
    n_flat_correct_pure = n_flat_correct_hyb = 0
    n_compounds_total = 0
    n_claims_with_compound = 0
    n_total = 0
    # Diagnostic counters so we can distinguish "LLM never called"
    # from "LLM called but returned nothing usable"
    n_llm_called = 0
    n_llm_empty_response = 0
    n_llm_parsed_empty = 0
    n_all_neutral_triples = 0

    for i, cid in enumerate(claim_ids, 1):
        triples_for_claim = scored.get(cid, [])
        claim_text = claims.get(cid, "").strip() or f"[claim_id={cid} — text not found]"
        r = gbf_by_cid.get(cid, {})
        hv = r.get("human_verdict", "")
        vanilla = r.get("without_kg_verdict", "") or NEI

        dual(f"\n[{i:2d}/{len(claim_ids)}]  claim_id={cid}")
        dual(f"  claim:          {claim_text[:180]}")
        dual(f"  human_verdict:  {hv}")

        if not triples_for_claim:
            dual("  no scored triples at all — pure NEI, hybrid → Vanilla-LLM")
            n_all_neutral_triples += 1  # count claims with no triples too
            v_hgbf_pure = NEI
            v_hgbf_hyb  = vanilla
            v_flat_pure = NEI
            v_flat_hyb  = vanilla
        else:
            polar_triples = [t for t in triples_for_claim
                             if abs(float(t.get("score", 0) or 0)) > 0]
            dual(f"  DIAG: {len(triples_for_claim)} triples "
                 f"({len(polar_triples)} polar) — calling LLM group identifier "
                 f"(sends ALL triples so neutrals can form compounds)")
            n_llm_called += 1
            group_id_result = identify_groups(
                llm, cid, claim_text, triples_for_claim, cache,
                max_triples_in_prompt=30, debug_first_n=debug_budget,
            )
            raw = group_id_result.get("raw_response", "")
            if not raw:
                dual(f"  DIAG: LLM returned EMPTY response")
                n_llm_empty_response += 1
            else:
                n_comp = len(group_id_result.get("compounds", []))
                dual(f"  DIAG: LLM responded, parsed {n_comp} compounds "
                     f"(raw len={len(raw)} chars)")
                if n_comp == 0:
                    n_llm_parsed_empty += 1
                    dual(f"  DIAG: raw response head (first 400 chars): "
                         f"{raw[:400].replace(chr(10), ' | ')}")

            dag = build_dag(cid, claim_text, triples_for_claim, group_id_result)
            v_hgbf_pure, root_mass = dag.evaluate()
            v_hgbf_hyb  = vanilla if v_hgbf_pure == NEI else v_hgbf_pure

            # Flat baseline: Yager over all polar triples' L2 BBAs (paper's method
            # without cluster dedup — sufficient for validation comparison)
            flat_bbas = [(*TripleLeaf(id="", E=float(t.get("score", 0) or 0),
                                       W=float(t.get("strength", 0) or 0)).bba(),)
                         for t in triples_for_claim
                         if abs(float(t.get("score", 0) or 0)) > 0]
            fused = yager(flat_bbas)
            v_flat_pure = decide(fused)
            v_flat_hyb  = vanilla if v_flat_pure == NEI else v_flat_pure

            n_comps = len(dag.compounds)
            n_compounds_total += n_comps
            if n_comps > 0:
                n_claims_with_compound += 1

            dual(f"  n_triples: {len(triples_for_claim)}  (polar: {len(polar_triples)})")
            dual(f"  compounds identified: {n_comps}")
            for c in dag.compounds:
                dual(f"    - [{c.type}] children={c.children} conf={c.confidence:.2f}"
                     f"  polarity_hint={c.polarity_hint}")
                if c.rationale:
                    dual(f"      rationale: {c.rationale[:200]}")

        dual(f"  H-GBF-DST pure   verdict: {v_hgbf_pure}   "
             f"({'OK' if v_hgbf_pure == hv else 'wrong'})")
        dual(f"  H-GBF-DST hybrid verdict: {v_hgbf_hyb}   "
             f"({'OK' if v_hgbf_hyb == hv else 'wrong'})")
        dual(f"  Flat Yager pure  verdict: {v_flat_pure}   "
             f"({'OK' if v_flat_pure == hv else 'wrong'})")
        dual(f"  Flat Yager hybrid verdict: {v_flat_hyb}   "
             f"({'OK' if v_flat_hyb == hv else 'wrong'})")

        n_total += 1
        if v_hgbf_pure == hv: n_hgbf_correct_pure += 1
        if v_hgbf_hyb  == hv: n_hgbf_correct_hyb  += 1
        if v_flat_pure == hv: n_flat_correct_pure += 1
        if v_flat_hyb  == hv: n_flat_correct_hyb  += 1

    save_cache(cache, cache_path)

    dual("\n" + "=" * 80)
    dual(f"Validation summary  —  {n_total} claims")
    dual(f"  H-GBF-DST pure   : {n_hgbf_correct_pure}/{n_total} correct  ({100*n_hgbf_correct_pure/max(n_total,1):.1f}%)")
    dual(f"  H-GBF-DST hybrid : {n_hgbf_correct_hyb}/{n_total} correct  ({100*n_hgbf_correct_hyb/max(n_total,1):.1f}%)")
    dual(f"  Flat Yager pure  : {n_flat_correct_pure}/{n_total} correct  ({100*n_flat_correct_pure/max(n_total,1):.1f}%)")
    dual(f"  Flat Yager hybrid: {n_flat_correct_hyb}/{n_total} correct  ({100*n_flat_correct_hyb/max(n_total,1):.1f}%)")
    dual(f"  Compounds emitted: {n_compounds_total} across {n_claims_with_compound}/{n_total} claims")
    dual("")
    dual("Diagnostic breakdown:")
    dual(f"  LLM was called      : {n_llm_called}/{n_total} claims")
    dual(f"  LLM returned EMPTY  : {n_llm_empty_response}   (likely API failure)")
    dual(f"  LLM returned but PARSED empty: {n_llm_parsed_empty}   (LLM emitted 0 compounds)")
    dual(f"  Skipped (all triples E=0)    : {n_all_neutral_triples}   (no signal for LLM)")
    dual(f"\nFull log written to: {log_path}")
    log.close()


if __name__ == "__main__":
    main()
