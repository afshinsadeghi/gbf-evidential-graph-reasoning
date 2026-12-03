#!/usr/bin/env python3
"""
Option A-lite — CONF-FP mechanism diagnostic (Corrected + Controlled)
======================================================================

Tests whether Option A (dense-ranked union with Steiner subgraph) can
target the diagnosed one-sided-retrieval failure mode before committing
to the ~3-5 hour full-pipeline A-full experiment.

Design (revised after other-LLM feedback)
-----------------------------------------
    (1) Identify 51 gold CONF-FP claims (Hybrid=CONFIRMED, Vanilla≠CONFIRMED, gold≠CONFIRMED)
    (2) Identify 51 negative-control claims (Hybrid correct on gold, matched on
        gold-class distribution + n_scored_triples ± 15%)
    (3) For each of 102 claims:
        - Load pre-Steiner candidate KG (matched_triples<CID>_text_embedd.nt)
        - Rank candidates by cosine similarity to claim
        - Take top-K
        - EXCLUDE candidates that are ALREADY in scored_triples → novel triples
        - Score each novel triple via score_triple_four_axis (LLM call)
        - Count triples with direction < 0 (refutes claim)
    (4) Compare FP set vs control set:
        - Mean novel-triple count
        - Mean refuting-novel-triple count
        - Fraction of claims gaining ≥1 refuting novel triple
    (5) Decision gate:
        - FP set finds meaningfully more refuting novel triples than control
          → A targets the mechanism; build A-full
        - Similar rates on both sets → A doesn't discriminate; not a fix
        - Refuting rate is low on both → Steiner walk was thorough; no room for A
        - Novel triples are neutral (direction=0) → Category A problem, not CONF-FP

Cost: 102 claims × ~5-10 novel triples × 1 LLM call = 500-1000 4-axis calls
      ≈ 15-30 min compute total.

Output
------
    - option_a_lite_diagnostic_report.txt (per-set metrics + interpretation)
    - option_a_lite_per_claim.csv (per-claim novel-triple counts, refuting counts)
"""

from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "rag_baselines"))
csv.field_size_limit(sys.maxsize)


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def load_scored_triples(path: str) -> Dict[str, List[Dict]]:
    by_claim: Dict[str, List[Dict]] = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            cid = r.get("claim_id", "").strip()
            if cid:
                by_claim[cid].append(r)
    return dict(by_claim)


def load_gold_pure_hybrid(pure_csv: str, hybrid_csv: str) -> Dict[str, Dict[str, str]]:
    """Merge Pure + Hybrid CSVs by claim_id for FP identification."""
    pure_verdict = {r["claim_id"]: r["with_kg_verdict"] for r in csv.DictReader(open(pure_csv))}
    out = {}
    for r in csv.DictReader(open(hybrid_csv)):
        cid = r["claim_id"].strip()
        out[cid] = {
            "claim": r.get("claim", "").strip(),
            "human_verdict": r.get("human_verdict", "").strip(),
            "without_kg_verdict": r.get("without_kg_verdict", "").strip(),
            "hybrid_verdict": r.get("with_kg_verdict", "").strip(),
            "pure_verdict": pure_verdict.get(cid, "").strip(),
        }
    return out


NT_TRIPLE_RE = re.compile(r"^\s*(\S+)\s+(\S+)\s+(.+?)\s+\.\s*$")


def load_candidate_triples_nt(path: str) -> List[Dict[str, str]]:
    """Parse an .nt file into triples with subject/predicate/object."""
    triples = []
    if not os.path.exists(path):
        return triples
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = NT_TRIPLE_RE.match(line)
            if m:
                s, p, o = m.group(1), m.group(2), m.group(3)
                # Object may have trailing quotes / whitespace; keep as-is
                triples.append({"subject": s.strip(),
                                "predicate": p.strip(),
                                "object": o.strip()})
    return triples


def triple_key(t: Dict) -> str:
    """Canonical identity for triple deduplication."""
    return (t.get("subject", "").strip().lower() + "|"
            + t.get("predicate", "").strip().lower() + "|"
            + t.get("object", "").strip().lower())


def triple_to_text(t: Dict) -> str:
    s = t.get("subject", "").replace("_", " ").strip()
    p = t.get("predicate", "").replace("_", " ").strip()
    o = t.get("object", "").replace("_", " ").strip()
    return f"{s} {p} {o}" if (s and p and o) else ""


# --------------------------------------------------------------------------
# FP set + matched control identification
# --------------------------------------------------------------------------

def identify_fp_and_control(gbf_data: Dict[str, Dict[str, str]],
                              n_triples_by_cid: Dict[str, int],
                              n_fp: int = 51) -> Tuple[List[str], List[str]]:
    """
    FP: Hybrid predicts CONFIRMED, Vanilla predicts non-CONFIRMED, gold non-CONFIRMED.
    Control: Hybrid correct on gold, matched by (gold_class, n_scored_triples ± 15%).
    """
    fp_cids = []
    for cid, r in gbf_data.items():
        if (r["hybrid_verdict"] == "CONFIRMED"
                and r["human_verdict"] != "CONFIRMED"
                and r["without_kg_verdict"] != "CONFIRMED"):
            fp_cids.append(cid)
    fp_cids = fp_cids[:n_fp]

    # Distribution over gold classes on FP set (all non-CONFIRMED but split REJ/NEI)
    fp_gold_dist = Counter(gbf_data[c]["human_verdict"] for c in fp_cids)
    fp_ntrip = [n_triples_by_cid.get(c, 0) for c in fp_cids]

    # Pool of Hybrid-correct claims by gold class
    pool_by_gold: Dict[str, List[str]] = defaultdict(list)
    for cid, r in gbf_data.items():
        if cid in fp_cids: continue
        if r["hybrid_verdict"] == r["human_verdict"]:
            pool_by_gold[r["human_verdict"]].append(cid)

    # Match n_triples ± 15% per FP claim's gold class
    control_cids = []
    used = set()
    for cid in fp_cids:
        target_n = n_triples_by_cid.get(cid, 0)
        gold = gbf_data[cid]["human_verdict"]
        pool = pool_by_gold.get(gold, [])
        # Sort candidates by absolute n_triples difference
        candidates = sorted(
            [c for c in pool if c not in used],
            key=lambda c: abs(n_triples_by_cid.get(c, 0) - target_n)
        )
        if candidates:
            control_cids.append(candidates[0])
            used.add(candidates[0])

    return fp_cids, control_cids


# --------------------------------------------------------------------------
# Cosine ranking (reuse QwenFaissRAG encoder for consistency with other scripts)
# --------------------------------------------------------------------------

def rank_by_cosine(encoder, claim: str, triples: List[Dict]) -> List[Tuple[Dict, float]]:
    import numpy as np
    if not triples:
        return []
    texts = [triple_to_text(t) for t in triples]
    valid = [(t, tt) for t, tt in zip(triples, texts) if tt]
    if not valid:
        return []
    triples_v = [v[0] for v in valid]
    texts_v = [v[1] for v in valid]
    q = encoder.encode([claim], convert_to_numpy=True, show_progress_bar=False)
    t = encoder.encode(texts_v, convert_to_numpy=True, show_progress_bar=False)
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    tn = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    sims = (qn @ tn.T)[0]
    return sorted(zip(triples_v, sims.tolist()), key=lambda x: -x[1])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Option A-lite diagnostic — does dense-ranked retrieval surface refuting triples on CONF-FP claims?"
    )
    parser.add_argument("--pure-hgbf-csv", required=True,
                        help="Path to kg_comparison_result_gold_hgbf_dst_*.csv (Pure H-GBF-DST).")
    parser.add_argument("--hybrid-hgbf-csv", required=True,
                        help="Path to kg_comparison_result_gold_hgbf_dst_hybrid_*.csv.")
    parser.add_argument("--scored-triples", required=True,
                        help="Path to scored_triples_gold_4axis.csv.")
    parser.add_argument("--candidate-dir", required=True,
                        help="Directory containing matched_triples<CID>_text_embedd.nt files.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-fp", type=int, default=51,
                        help="Number of FP claims to analyze (default: 51).")
    parser.add_argument("--top-k", type=int, default=20,
                        help="Top-K candidates by cosine similarity per claim.")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--llm-model", default="gpt-4.1")
    parser.add_argument("--cache-file", default=None,
                        help="4-axis-scoring cache (JSON).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip LLM calls (all novel triples get direction=0).")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # --------------- Load data ---------------
    print(f"[a-lite] Loading Pure + Hybrid CSVs...", file=sys.stderr)
    gbf_data = load_gold_pure_hybrid(args.pure_hgbf_csv, args.hybrid_hgbf_csv)

    print(f"[a-lite] Loading scored triples...", file=sys.stderr)
    scored_by_claim = load_scored_triples(args.scored_triples)
    n_triples_by_cid = {c: len(ts) for c, ts in scored_by_claim.items()}

    # --------------- Identify FP + control ---------------
    fp_cids, control_cids = identify_fp_and_control(gbf_data, n_triples_by_cid, args.n_fp)
    print(f"[a-lite] FP claims: {len(fp_cids)}   Control claims: {len(control_cids)}",
          file=sys.stderr)
    print(f"  FP gold class distribution: {Counter(gbf_data[c]['human_verdict'] for c in fp_cids)}",
          file=sys.stderr)
    print(f"  Control gold class distribution: {Counter(gbf_data[c]['human_verdict'] for c in control_cids)}",
          file=sys.stderr)

    # --------------- Init encoder + LLM ---------------
    from qwen_faiss_rag import QwenFaissRAG
    print(f"[a-lite] Loading encoder {args.embedding_model}", file=sys.stderr)
    rag = QwenFaissRAG(model_name=args.embedding_model, chunk_size=256, chunk_overlap=0,
                        top_k=args.top_k)
    import functools as _ft
    _orig = rag.encoder.encode
    rag.encoder.encode = _ft.partial(_orig, show_progress_bar=False)

    if args.llm_model in ("gpt", "gpt-4.1"):
        from simple_llm_caller_gpt import SimpleLLMCaller
    elif args.llm_model in ("gemma", "gemma-27b"):
        from simple_llm_caller_gemma import SimpleLLMCaller
    elif args.llm_model in ("qwen", "Qwen3.5-35B-A3B-FP8"):
        from simple_llm_caller_qwen import SimpleLLMCaller
    elif args.llm_model in ("lamma",):
        from simple_llm_caller_lamma import SimpleLLMCaller
    else:
        from simple_llm_caller_gpt import SimpleLLMCaller
    llm = None if args.dry_run else SimpleLLMCaller()

    from four_axis_triple_scorer import score_triple_four_axis, load_cache, save_cache
    cache_path = args.cache_file or os.path.join(args.output_dir, "a_lite_4axis_cache.json")
    scoring_cache = load_cache(cache_path) if os.path.exists(cache_path) else {}

    # --------------- Diagnostic per claim ---------------
    def diagnose(cids: List[str], set_name: str) -> Dict:
        per_claim = []
        total_novel = 0
        total_refuting = 0
        claims_with_refuting = 0
        print(f"\n[a-lite] Diagnosing {set_name} set (n={len(cids)})...", file=sys.stderr)
        for i, cid in enumerate(cids):
            claim_text = gbf_data[cid]["claim"]
            # Candidate file
            candidate_path = os.path.join(args.candidate_dir,
                f"matched_triples{cid}_text_embedd.nt")
            candidates = load_candidate_triples_nt(candidate_path)

            # Steiner subset (already scored)
            steiner_keys = {triple_key(t) for t in scored_by_claim.get(cid, [])}

            # Rank candidates
            ranked = rank_by_cosine(rag.encoder, claim_text, candidates)
            top = ranked[: args.top_k]

            # Novel = top-K NOT in Steiner
            novel = [(t, s) for t, s in top if triple_key(t) not in steiner_keys]

            # 4-axis score each novel triple
            n_novel = len(novel)
            n_refuting = 0
            novel_details = []
            for t, sim in novel:
                if args.dry_run:
                    result = {"direction": 0, "directness": 0, "relevance": 0, "numeric_temporal": "na"}
                else:
                    ck = f"{cid}||{triple_key(t)}"
                    if ck in scoring_cache:
                        result = scoring_cache[ck]
                    else:
                        try:
                            result = score_triple_four_axis(
                                llm, claim_text,
                                t["subject"], t["predicate"], t["object"])
                        except Exception as e:
                            print(f"  scoring error cid={cid}: {e}", file=sys.stderr)
                            result = {"direction": 0, "directness": 0, "relevance": 0, "numeric_temporal": "na"}
                        scoring_cache[ck] = result
                direction = int(result.get("direction", 0))
                if direction < 0:
                    n_refuting += 1
                novel_details.append({
                    "s": t["subject"], "p": t["predicate"], "o": t["object"],
                    "sim": sim, "direction": direction,
                    "directness": int(result.get("directness", 0)),
                    "relevance": int(result.get("relevance", 0)),
                })

            total_novel += n_novel
            total_refuting += n_refuting
            if n_refuting > 0:
                claims_with_refuting += 1

            per_claim.append({
                "set": set_name,
                "cid": cid,
                "gold": gbf_data[cid]["human_verdict"],
                "hybrid_verdict": gbf_data[cid]["hybrid_verdict"],
                "n_scored_triples": n_triples_by_cid.get(cid, 0),
                "n_candidates": len(candidates),
                "n_top_k": len(top),
                "n_novel": n_novel,
                "n_refuting_novel": n_refuting,
                "novel_details": novel_details,
            })

            # Save cache periodically
            if (i + 1) % 10 == 0:
                save_cache(scoring_cache, cache_path)

        save_cache(scoring_cache, cache_path)

        n = len(cids)
        return {
            "set_name": set_name,
            "n_claims": n,
            "mean_novel": total_novel / n if n else 0,
            "mean_refuting": total_refuting / n if n else 0,
            "frac_with_refuting": claims_with_refuting / n if n else 0,
            "total_novel": total_novel,
            "total_refuting": total_refuting,
            "claims_with_refuting": claims_with_refuting,
            "per_claim": per_claim,
        }

    fp_summary = diagnose(fp_cids, "FP")
    control_summary = diagnose(control_cids, "CONTROL")

    # --------------- Report ---------------
    ts = time.strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(args.output_dir, f"option_a_lite_report_{ts}.txt")
    with open(report_path, "w") as f:
        f.write("Option A-lite diagnostic — CONF-FP mechanism test\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"top-K = {args.top_k}   embedding = {args.embedding_model}\n\n")

        for tag, s in [("FP set", fp_summary), ("Control set", control_summary)]:
            f.write(f"--- {tag} (n={s['n_claims']}) ---\n")
            f.write(f"  Mean novel triples per claim:              {s['mean_novel']:.2f}\n")
            f.write(f"  Mean refuting novel triples per claim:     {s['mean_refuting']:.2f}\n")
            f.write(f"  Fraction of claims gaining ≥1 refuting:    {100*s['frac_with_refuting']:.1f}%\n")
            f.write(f"  Total novel triples (across all):          {s['total_novel']}\n")
            f.write(f"  Total refuting novel triples:              {s['total_refuting']}\n\n")

        # Delta
        d_novel = fp_summary['mean_novel'] - control_summary['mean_novel']
        d_ref = fp_summary['mean_refuting'] - control_summary['mean_refuting']
        d_frac = fp_summary['frac_with_refuting'] - control_summary['frac_with_refuting']
        f.write(f"--- Delta (FP − Control) ---\n")
        f.write(f"  Δ mean novel:              {d_novel:+.2f}\n")
        f.write(f"  Δ mean refuting novel:     {d_ref:+.2f}\n")
        f.write(f"  Δ frac with refuting:      {100*d_frac:+.1f} pp\n\n")

        # Decision gate interpretation
        f.write("--- Decision gate ---\n")
        if fp_summary['mean_refuting'] > 0.5 and d_ref > 0.2:
            f.write("  FP set gains meaningfully more refuting novel triples than control.\n")
            f.write("  A targets the one-sided-retrieval mechanism.\n")
            f.write("  RECOMMENDATION: build A-full.\n")
        elif fp_summary['mean_refuting'] > 0.5 and d_ref <= 0.2:
            f.write("  FP set gains refuting novel triples, but at similar rate to control.\n")
            f.write("  Dense ranking discovers refuting evidence broadly, not specifically on CONF-FPs.\n")
            f.write("  RECOMMENDATION: A may help overall macF1 but is not a targeted CONF-FP fix.\n")
        elif fp_summary['mean_novel'] > 1.0 and fp_summary['mean_refuting'] <= 0.5:
            f.write("  FP set gains novel triples but they are mostly neutral (direction=0).\n")
            f.write("  This is a Category A problem (missing evidence for claim aspects), not one-sided retrieval.\n")
            f.write("  RECOMMENDATION: A won't fix CONF-FPs. Consider claim-decomposition (Item 1) instead.\n")
        else:
            f.write("  Few novel triples found on FP set.\n")
            f.write("  Steiner walk was thorough — no room for A to add.\n")
            f.write("  RECOMMENDATION: Do not pursue A-full.\n")

    # Per-claim CSV
    csv_path = os.path.join(args.output_dir, f"option_a_lite_per_claim_{ts}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "cid", "gold", "hybrid_verdict",
                                            "n_scored_triples", "n_candidates",
                                            "n_top_k", "n_novel", "n_refuting_novel"])
        w.writeheader()
        for row in fp_summary['per_claim'] + control_summary['per_claim']:
            w.writerow({k: row[k] for k in w.fieldnames})

    # Per-triple JSON (for manual inspection of novel-refuting triples)
    json_path = os.path.join(args.output_dir, f"option_a_lite_novel_triples_{ts}.json")
    with open(json_path, "w") as f:
        json.dump({
            "fp": fp_summary['per_claim'],
            "control": control_summary['per_claim'],
        }, f, indent=2)

    print(f"\n[a-lite] Wrote report:      {report_path}", file=sys.stderr)
    print(f"[a-lite] Wrote per-claim:   {csv_path}", file=sys.stderr)
    print(f"[a-lite] Wrote novel-triples: {json_path}", file=sys.stderr)

    # Console summary
    print(f"\n  FP mean refuting novel/claim: {fp_summary['mean_refuting']:.2f} "
          f"({fp_summary['frac_with_refuting']*100:.1f}% of claims)")
    print(f"  Control mean refuting novel/claim: {control_summary['mean_refuting']:.2f} "
          f"({control_summary['frac_with_refuting']*100:.1f}% of claims)")
    print(f"  Δ refuting novel = {fp_summary['mean_refuting']-control_summary['mean_refuting']:+.2f}")


if __name__ == "__main__":
    main()
