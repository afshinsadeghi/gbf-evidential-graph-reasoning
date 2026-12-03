#!/usr/bin/env python3
"""
Claim-Decomposition DST — neurosymbolic follow-up experiment (Item 1)
=====================================================================

Extends H-GBF-DST by parsing claims into logical conjuncts (sub-claims)
and scoring each sub-claim independently before combining via the
conjunction operator. Targets Category B errors: claims where one
conjunct is verified by retrieval and another is unaddressed, but the
current pipeline collapses to a single polar mass.

Pipeline per claim
------------------
    (1) LLM call decomposes the claim into sub-claim conjuncts AND
        attributes each retrieved triple to the sub-claim(s) it
        addresses. Output shape:
            {
              "sub_claims": ["s1", "s2", ...],
              "attributions": {"1": [1], "2": [1,2], "3": [2], ...}
            }
        (1-based triple index → list of 1-based sub-claim indices)
    (2) For each sub-claim, Yager-combine the L2 BBAs of its attributed
        triples (using existing 4-axis scores — no re-scoring).
    (3) Combine sub-claim BBAs into the root BBA via the conjunction
        operator:
            m_C   = ∏ m_C_i         (all conjuncts confirmed)
            m_R   = 1 − ∏(1 − m_R_i) (any conjunct refuted)
            m_Θ   = 1 − m_C − m_R    (residual, clamped ≥0)
    (4) Arg-max decoding with abstention (nei_gamma), plus optional
        Vanilla-LLM fallback for the Hybrid variant.

Atomic claims (N=1 sub-claim) reduce to the existing Pure H-GBF-DST
behavior — no change from decomposition. This is expected and desired:
"not all claims have several aspects."

Output CSV matches kg_comparison_result_*_hgbf_dst.csv schema for
schema-compatible bootstrap CI analysis.
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
csv.field_size_limit(sys.maxsize)

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


def _import_llm_caller(name: str):
    if name in ("gpt", "gpt-4.1"):
        from simple_llm_caller_gpt import SimpleLLMCaller
    elif name in ("gemma", "gemma-27b"):
        from simple_llm_caller_gemma import SimpleLLMCaller
    elif name in ("qwen",):
        from simple_llm_caller_qwen import SimpleLLMCaller
    elif name in ("llama", "llama-70b", "lamma"):
        from simple_llm_caller_lamma import SimpleLLMCaller
    else:
        from simple_llm_caller_gpt import SimpleLLMCaller
    return SimpleLLMCaller


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

DECOMPOSITION_PROMPT = """You are a claim decomposition assistant. Given a claim and a list of retrieved knowledge-graph triples, do two things:

(A) Decompose the CLAIM into its logical conjuncts (sub-claims).
    - If the claim asserts a single fact, return exactly one sub-claim (the claim itself).
    - If the claim asserts multiple facts joined by AND (explicit or implicit), return one sub-claim per fact.
    - Do not decompose disjunctions or conditionals — treat those as single sub-claims.
    - Do not add sub-claims that are not present in the original claim.

(B) For each retrieved TRIPLE, indicate which sub-claim(s) it addresses.
    A triple addresses a sub-claim if it provides evidence for or against that sub-claim.
    A triple may address multiple sub-claims, one, or none.

CLAIM:
{claim}

TRIPLES (1-based indexing):
{triples_block}

Respond with STRICT JSON only (no commentary):

{{
  "sub_claims": [
    "first sub-claim text",
    "second sub-claim text"
  ],
  "attributions": {{
    "1": [1, 2],
    "2": [1],
    "3": [],
    "4": [2]
  }}
}}

Notes:
- Keys of "attributions" are triple indices (1-based).
- Values are lists of sub-claim indices (1-based) the triple addresses; use empty list if none.
- If the claim is atomic, "sub_claims" has length 1 and every attributed triple maps to [1].
"""


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------

def load_scored_triples(path: str) -> Dict[str, List[Dict]]:
    by_claim: Dict[str, List[Dict]] = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            cid = r.get("claim_id", "").strip()
            if cid:
                by_claim[cid].append(r)
    return dict(by_claim)


def load_gold_and_vanilla(gbf_csv: str) -> Dict[str, Dict[str, str]]:
    out = {}
    with open(gbf_csv, newline="") as f:
        for r in csv.DictReader(f):
            cid = r["claim_id"].strip()
            out[cid] = {
                "claim": r.get("claim", "").strip(),
                "human_verdict": r.get("human_verdict", "").strip(),
                "without_kg_verdict": r.get("without_kg_verdict", "").strip(),
                "answer_verdict": r.get("answer_verdict", "").strip(),
            }
    return out


def format_triples_block(triples: List[Dict], max_triples: int) -> str:
    if len(triples) > max_triples:
        triples = triples[:max_triples]
    lines = []
    for i, t in enumerate(triples):
        s = t.get("subject", "").replace("_", " ").strip()
        p = t.get("predicate", "").replace("_", " ").strip()
        o = t.get("object", "").replace("_", " ").strip()
        lines.append(f"[{i+1}] {s} — {p} — {o}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 4-axis refined (E, W) per triple  (V1 refinement — matches Pure H-GBF-DST)
# --------------------------------------------------------------------------

def refined_ew(t: Dict) -> Tuple[float, float]:
    try:
        d = int(t.get("direction", 0))
        rel = int(t.get("relevance", 0))
        dr = int(t.get("directness", 0))
    except (TypeError, ValueError):
        d, rel, dr = 0, 0, 0
    nt = (t.get("numeric_temporal", "") or "").strip().lower()
    E = float(d * rel)
    W = dr / 2.0
    if nt == "mismatch":
        E = -abs(E)
    elif nt == "match":
        W = min(1.0, 1.2 * W)
    return E, W


def l2_bba(E: float, W: float) -> Tuple[float, float, float]:
    m_C = ((max(E, 0.0) / 2.0) ** 2) * W
    m_R = ((max(-E, 0.0) / 2.0) ** 2) * W
    m_theta = max(0.0, 1.0 - m_C - m_R)
    return (m_C, m_R, m_theta)


# --------------------------------------------------------------------------
# Yager combination (frame {C, R}, conflict → Θ)
# --------------------------------------------------------------------------

def yager_combine(m1, m2):
    c1, r1, t1 = m1; c2, r2, t2 = m2
    c = c1*c2 + c1*t2 + t1*c2
    r = r1*r2 + r1*t2 + t1*r2
    K = c1*r2 + r1*c2
    t = t1*t2 + K
    return (c, r, t)


def yager_reduce(bbas: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    if not bbas:
        return (0.0, 0.0, 1.0)
    result = bbas[0]
    for m in bbas[1:]:
        result = yager_combine(result, m)
    return result


# --------------------------------------------------------------------------
# Conjunction operator over sub-claim BBAs
# --------------------------------------------------------------------------

def conjunction_combine(sub_bbas: List[Tuple[float, float, float]]
                        ) -> Tuple[float, float, float]:
    """
    Combine N sub-claim BBAs into the root BBA under conjunction semantics:
      m_C(root)   = ∏ m_C_i             (all conjuncts must be supported)
      m_R(root)   = 1 − ∏(1 − m_R_i)    (any conjunct refuted refutes claim)
      m_Θ(root)   = 1 − m_C − m_R       (residual, clamped ≥ 0)
    If sub_bbas is empty, return total ignorance.
    """
    if not sub_bbas:
        return (0.0, 0.0, 1.0)
    m_C = 1.0
    prod_1_minus_R = 1.0
    for c, r, _ in sub_bbas:
        m_C *= c
        prod_1_minus_R *= (1.0 - r)
    m_R = 1.0 - prod_1_minus_R
    m_theta = max(0.0, 1.0 - m_C - m_R)
    return (m_C, m_R, m_theta)


def decode_verdict(m: Tuple[float, float, float], nei_gamma: float = 1.0) -> str:
    m_C, m_R, m_theta = m
    v_theta = nei_gamma * m_theta
    if v_theta >= m_C and v_theta >= m_R:
        return NEI
    return "CONFIRMED" if m_C >= m_R else "REJECTED"


# --------------------------------------------------------------------------
# LLM decomposition + attribution
# --------------------------------------------------------------------------

JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)


def parse_decomposition(raw: str, n_triples: int) -> Optional[Dict]:
    """Extract the JSON object from LLM response, return None on parse failure."""
    if not raw:
        return None
    m = JSON_BLOCK_RE.search(raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    sub_claims = obj.get("sub_claims") or []
    if not isinstance(sub_claims, list) or not sub_claims:
        return None
    attributions_raw = obj.get("attributions") or {}
    if not isinstance(attributions_raw, dict):
        return None
    # Normalize keys to int, values to list of int
    attributions: Dict[int, List[int]] = {}
    for k, v in attributions_raw.items():
        try:
            ki = int(k)
            if not (1 <= ki <= n_triples):
                continue
            if isinstance(v, list):
                vs = [int(x) for x in v if 1 <= int(x) <= len(sub_claims)]
                attributions[ki] = vs
        except (TypeError, ValueError):
            continue
    return {"sub_claims": sub_claims, "attributions": attributions}


def decompose_and_attribute(caller, claim: str, triples: List[Dict],
                             max_triples: int, cache: Dict[str, Dict],
                             cid: str, dry_run: bool = False) -> Dict:
    if cid in cache:
        return cache[cid]

    if not triples:
        result = {"sub_claims": [claim or "(no claim text)"], "attributions": {}}
        cache[cid] = result
        return result

    if dry_run:
        # Fake decomposition: treat every claim as atomic, attribute all triples
        result = {"sub_claims": [claim], "attributions": {i+1: [1] for i in range(min(len(triples), max_triples))}}
        cache[cid] = result
        return result

    triples_block = format_triples_block(triples, max_triples)
    prompt = DECOMPOSITION_PROMPT.format(claim=claim, triples_block=triples_block)
    try:
        raw = caller.call(prompt)
    except Exception as e:
        # LLM error → fall back to atomic
        result = {"sub_claims": [claim], "attributions": {i+1: [1] for i in range(min(len(triples), max_triples))}}
        cache[cid] = result
        return result

    parsed = parse_decomposition(raw, n_triples=min(len(triples), max_triples))
    if parsed is None:
        # Malformed → fall back to atomic
        result = {"sub_claims": [claim], "attributions": {i+1: [1] for i in range(min(len(triples), max_triples))}}
    else:
        result = parsed
    cache[cid] = result
    return result


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Claim-decomposition DST (neurosymbolic Item 1 follow-up)."
    )
    parser.add_argument("--scored-triples", type=str, required=True)
    parser.add_argument("--gbf-csv", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True,
                        choices=["docs", "gold", "answer", "pubhealth"])
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--llm-model", type=str, default="gpt-4.1")
    parser.add_argument("--nei-gamma", type=float, default=1.0)
    parser.add_argument("--max-triples-in-prompt", type=int, default=30)
    parser.add_argument("--limit", "--max-claims", dest="limit", type=int, default=0)
    parser.add_argument("--cache-file", type=str, default=None,
                        help="JSON cache of decomposition+attribution per claim.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip LLM calls; treat every claim as atomic (equivalent to Pure H-GBF-DST).")
    parser.add_argument("--debug-samples", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load inputs
    print(f"[claim-decomp mode={args.mode}] loading data", file=sys.stderr)
    triples_by_claim = load_scored_triples(args.scored_triples)
    gbf_data = load_gold_and_vanilla(args.gbf_csv)
    print(f"  loaded {len(triples_by_claim)} claims-with-triples, {len(gbf_data)} rows in gbf",
          file=sys.stderr)

    # Cache
    cache_file = args.cache_file or os.path.join(
        args.output_dir, f"claim_decomp_cache_{args.mode}.json")
    cache: Dict[str, Dict] = {}
    if os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                cache = json.load(f)
            # Normalize attribution keys to int (JSON stringifies them)
            for cid, obj in cache.items():
                if "attributions" in obj:
                    obj["attributions"] = {int(k): v for k, v in obj["attributions"].items()}
            print(f"  loaded {len(cache)} cached decompositions", file=sys.stderr)
        except Exception as e:
            print(f"  cache load failed: {e}", file=sys.stderr)

    caller = None if args.dry_run else _import_llm_caller(args.llm_model)()

    ordered_cids = list(gbf_data.keys())
    if args.limit > 0:
        ordered_cids = ordered_cids[: args.limit]

    debug_left = args.debug_samples
    t0 = time.time()
    out_rows: List[Dict[str, str]] = []
    n_atomic = 0; n_multi = 0
    sub_claim_counts = []
    for i, cid in enumerate(ordered_cids):
        row = gbf_data[cid]
        claim = row["claim"] or "(no claim text)"
        triples = triples_by_claim.get(cid, [])[: args.max_triples_in_prompt]

        # 1. Decompose + attribute
        dec = decompose_and_attribute(caller, claim, triples,
                                       args.max_triples_in_prompt, cache, cid,
                                       dry_run=args.dry_run)
        sub_claims = dec["sub_claims"]
        attributions = dec.get("attributions", {})
        n_subs = len(sub_claims)
        sub_claim_counts.append(n_subs)
        if n_subs <= 1: n_atomic += 1
        else: n_multi += 1

        # 2. Build per-triple L2 BBAs (from existing 4-axis scores — no re-scoring)
        triple_bbas: List[Tuple[float, float, float]] = []
        for t in triples:
            E, W = refined_ew(t)
            triple_bbas.append(l2_bba(E, W))

        # 3. Distribute BBAs across sub-claims per LLM attribution
        sub_claim_bbas: Dict[int, List[Tuple[float, float, float]]] = defaultdict(list)
        for t_idx_1based, sc_idxs in attributions.items():
            t_idx_0 = t_idx_1based - 1
            if 0 <= t_idx_0 < len(triple_bbas):
                for sc_idx_1 in sc_idxs:
                    sub_claim_bbas[sc_idx_1].append(triple_bbas[t_idx_0])

        # 4. Yager per sub-claim → sub-claim BBA
        per_sub: List[Tuple[float, float, float]] = []
        for sc_idx_1 in range(1, n_subs + 1):
            bbas = sub_claim_bbas.get(sc_idx_1, [])
            per_sub.append(yager_reduce(bbas))

        # 5. Root BBA via conjunction (or identity if atomic)
        if n_subs == 1:
            root = per_sub[0]
        else:
            root = conjunction_combine(per_sub)

        pure_verdict = decode_verdict(root, nei_gamma=args.nei_gamma)

        # Hybrid: Vanilla-LLM fallback on abstain
        vllm = row.get("without_kg_verdict", NEI)
        hyb_verdict = vllm if pure_verdict == NEI else pure_verdict

        if debug_left > 0:
            print(f"[claim-decomp] cid={cid}  n_subs={n_subs}  "
                  f"root=({root[0]:.3f},{root[1]:.3f},{root[2]:.3f})  "
                  f"pure={pure_verdict}  hyb={hyb_verdict}", file=sys.stderr)
            if n_subs > 1:
                print(f"  sub_claims: {sub_claims}", file=sys.stderr)
            debug_left -= 1

        out_rows.append({
            "claim_id": cid,
            "human_verdict": row["human_verdict"],
            "answer_verdict": row.get("answer_verdict", ""),
            "without_kg_verdict": row["without_kg_verdict"],
            "pure_verdict": pure_verdict,
            "hybrid_verdict": hyb_verdict,
            "m_C": f"{root[0]:.4f}",
            "m_R": f"{root[1]:.4f}",
            "m_theta": f"{root[2]:.4f}",
            "n_sub_claims": n_subs,
        })

        if (i + 1) % 25 == 0:
            # Persist cache (with string keys for JSON)
            with open(cache_file, "w") as f:
                json.dump({k: {**v, "attributions": {str(a): b for a, b in v.get("attributions", {}).items()}}
                           for k, v in cache.items()}, f)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(ordered_cids)}  elapsed={time.time()-t0:.1f}s  "
                  f"atomic={n_atomic}  multi={n_multi}", file=sys.stderr)

    # Final cache save
    with open(cache_file, "w") as f:
        json.dump({k: {**v, "attributions": {str(a): b for a, b in v.get("attributions", {}).items()}}
                   for k, v in cache.items()}, f)

    # Decomposition summary
    from collections import Counter
    print(f"\n[claim-decomp] decomposition summary:", file=sys.stderr)
    print(f"  atomic (n_subs=1): {n_atomic} / {len(ordered_cids)} = "
          f"{100*n_atomic/max(len(ordered_cids),1):.1f}%", file=sys.stderr)
    print(f"  multi  (n_subs>1): {n_multi}", file=sys.stderr)
    dist = Counter(sub_claim_counts)
    print(f"  sub-claim count distribution: {dict(sorted(dist.items()))}", file=sys.stderr)

    # Write output CSVs — Pure + Hybrid (matches run_hgbf_dst.py convention)
    ts = time.strftime("%Y%m%d_%H%M%S")
    pure_csv = os.path.join(args.output_dir,
        f"kg_comparison_result_{args.mode}_claim_decomp_dst_{ts}.csv")
    hyb_csv = os.path.join(args.output_dir,
        f"kg_comparison_result_{args.mode}_claim_decomp_dst_hybrid_{ts}.csv")

    fieldnames = ["claim_id", "with_kg_verdict", "human_verdict", "answer_verdict",
                  "with_kg_vs_human_is_correct", "without_kg_verdict",
                  "m_C", "m_R", "m_theta", "n_sub_claims"]

    for path, verdict_key in [(pure_csv, "pure_verdict"), (hyb_csv, "hybrid_verdict")]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in out_rows:
                w.writerow({
                    "claim_id": r["claim_id"],
                    "with_kg_verdict": r[verdict_key],
                    "human_verdict": r["human_verdict"],
                    "answer_verdict": r["answer_verdict"],
                    "with_kg_vs_human_is_correct": str(r[verdict_key] == r["human_verdict"]),
                    "without_kg_verdict": r["without_kg_verdict"],
                    "m_C": r["m_C"], "m_R": r["m_R"], "m_theta": r["m_theta"],
                    "n_sub_claims": r["n_sub_claims"],
                })
        print(f"[claim-decomp] wrote {path}", file=sys.stderr)

    _quick_report(out_rows, args.mode, args.output_dir, ts, args, n_atomic, n_multi)


def _quick_report(rows, mode, output_dir, ts, args, n_atomic, n_multi):
    CLASSES = ("CONFIRMED", "REJECTED", NEI)

    def score(pairs):
        n = len(pairs); corr = sum(1 for p, g in pairs if p == g)
        macf1 = 0.0; per = {}
        for cls in CLASSES:
            tp = sum(1 for p, g in pairs if p == cls and g == cls)
            fp = sum(1 for p, g in pairs if p == cls and g != cls)
            fn = sum(1 for p, g in pairs if p != cls and g == cls)
            pr = tp/(tp+fp) if (tp+fp) else 0.0
            rc = tp/(tp+fn) if (tp+fn) else 0.0
            f1 = 2*pr*rc/(pr+rc) if (pr+rc) else 0.0
            macf1 += f1; per[cls] = f1
        return {"n": n, "acc": 100*corr/n if n else 0.0, "macF1": 100*macf1/3, "per": per}

    pure = [(r["pure_verdict"], r["human_verdict"]) for r in rows if r["human_verdict"]]
    hyb  = [(r["hybrid_verdict"], r["human_verdict"]) for r in rows if r["human_verdict"]]
    m_p = score(pure); m_h = score(hyb)

    # Also score conditioned on atomic vs multi
    pure_atomic = [(r["pure_verdict"], r["human_verdict"]) for r in rows
                   if r["human_verdict"] and int(r["n_sub_claims"]) == 1]
    pure_multi  = [(r["pure_verdict"], r["human_verdict"]) for r in rows
                   if r["human_verdict"] and int(r["n_sub_claims"]) > 1]
    hyb_atomic  = [(r["hybrid_verdict"], r["human_verdict"]) for r in rows
                   if r["human_verdict"] and int(r["n_sub_claims"]) == 1]
    hyb_multi   = [(r["hybrid_verdict"], r["human_verdict"]) for r in rows
                   if r["human_verdict"] and int(r["n_sub_claims"]) > 1]
    m_pa = score(pure_atomic); m_pm = score(pure_multi)
    m_ha = score(hyb_atomic);  m_hm = score(hyb_multi)

    txt = os.path.join(output_dir, f"claim_decomp_metrics_{mode}_{ts}.txt")
    with open(txt, "w") as f:
        f.write(f"Claim-Decomposition-DST metrics — mode={mode}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"LLM model: {args.llm_model}\n")
        f.write(f"nei_gamma: {args.nei_gamma}   max_triples_in_prompt: {args.max_triples_in_prompt}\n")
        f.write(f"decomposition summary: atomic={n_atomic}  multi={n_multi}\n\n")
        for tag, m in [("Pure Claim-Decomp-DST", m_p), ("Hybrid Claim-Decomp-DST", m_h)]:
            f.write(f"--- {tag} (all n={m['n']}) ---\n")
            f.write(f"  accuracy: {m['acc']:.2f}%   macro-F1: {m['macF1']:.2f}%\n")
            for cls in CLASSES:
                short = {"CONFIRMED": "CONF", "REJECTED": "REJ", NEI: "NEI"}[cls]
                f.write(f"    {short:5s} F1 = {100*m['per'][cls]:.2f}%\n")
            f.write("\n")
        f.write("--- Atomic-only subset (Pure) ---\n")
        f.write(f"  n={m_pa['n']}  acc={m_pa['acc']:.2f}%  macF1={m_pa['macF1']:.2f}%\n")
        f.write("--- Multi-conjunct subset (Pure) ---\n")
        f.write(f"  n={m_pm['n']}  acc={m_pm['acc']:.2f}%  macF1={m_pm['macF1']:.2f}%\n\n")
        f.write("--- Atomic-only subset (Hybrid) ---\n")
        f.write(f"  n={m_ha['n']}  acc={m_ha['acc']:.2f}%  macF1={m_ha['macF1']:.2f}%\n")
        f.write("--- Multi-conjunct subset (Hybrid) ---\n")
        f.write(f"  n={m_hm['n']}  acc={m_hm['acc']:.2f}%  macF1={m_hm['macF1']:.2f}%\n")

    print(f"[claim-decomp] wrote metrics: {txt}", file=sys.stderr)
    print(f"  Pure   acc={m_p['acc']:.2f}  macF1={m_p['macF1']:.2f}", file=sys.stderr)
    print(f"  Hybrid acc={m_h['acc']:.2f}  macF1={m_h['macF1']:.2f}", file=sys.stderr)
    print(f"  MULTI-CONJUNCT subset (n={m_pm['n']}): "
          f"Pure acc={m_pm['acc']:.2f} macF1={m_pm['macF1']:.2f}  |  "
          f"Hyb acc={m_hm['acc']:.2f} macF1={m_hm['macF1']:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
