#!/usr/bin/env python3
"""
Option A-full — Dense-ranked union with Steiner subgraph (Pure + Hybrid)
==========================================================================

Runs the full-pipeline version of Option A: for each claim, unions the
Steiner-subgraph scored triples with dense-retrieved top-K candidates
from the pre-Steiner set, scores the newly-added candidates via 4-axis
LLM prompt, and runs Yager combination over the union.

Unlike A-lite (which was a diagnostic on 51+51 claims), this runs across
the full evaluation set and produces Pure + Hybrid CSVs schema-compatible
with kg_comparison_result_*_hgbf_dst.csv, so bootstrap CI consumes them
directly.

This version applies FLAT Yager over the union (not the full H-GBF-DST
DAG). Justification: this is the cleanest test of whether dense-retrieval
UNION brings usable signal. Layering the compound-identification DAG on
top of the union is a follow-up (would require re-running group_identifier
LLM on the union set — additional LLM cost).

Pipeline per claim
------------------
    (1) Load pre-Steiner candidates from matched_triples<CID>_text_embedd.nt
    (2) Load existing scored_triples (Steiner subgraph, 4-axis annotated)
    (3) Embed claim + candidates; rank by cosine similarity
    (4) Take top-K, exclude those already in Steiner → NOVEL candidates
    (5) Score NOVEL candidates via 4-axis LLM prompt (this is the LLM cost)
    (6) Build L2 BBAs for Steiner triples (from existing 4-axis) + novel triples
    (7) Yager-combine → Pure verdict
    (8) Vanilla-LLM fallback on abstention → Hybrid verdict

Estimated cost: 588 gold claims × ~5-10 novel triples × 1 LLM call = 3000-6000
4-axis calls ≈ 1-3 hours at ~1-2s per call.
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
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "rag_baselines"))
csv.field_size_limit(sys.maxsize)

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


# --------------------------------------------------------------------------
# L2 BBA + Yager (identical to Pure H-GBF-DST)
# --------------------------------------------------------------------------

def refined_ew_from_scored_row(r: Dict) -> Tuple[float, float]:
    try:
        d = int(r.get("direction", 0))
        rel = int(r.get("relevance", 0))
        dr = int(r.get("directness", 0))
    except (TypeError, ValueError):
        d, rel, dr = 0, 0, 0
    nt = (r.get("numeric_temporal", "") or "").strip().lower()
    E = float(d * rel)
    W = dr / 2.0
    if nt == "mismatch":
        E = -abs(E)
    elif nt == "match":
        W = min(1.0, 1.2 * W)
    return E, W


def refined_ew_from_axis_dict(axis: Dict) -> Tuple[float, float]:
    d = int(axis.get("direction", 0))
    rel = int(axis.get("relevance", 0))
    dr = int(axis.get("directness", 0))
    nt = (axis.get("numeric_temporal", "") or "").strip().lower()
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


def yager_combine(m1, m2):
    c1, r1, t1 = m1; c2, r2, t2 = m2
    c = c1*c2 + c1*t2 + t1*c2
    r = r1*r2 + r1*t2 + t1*r2
    K = c1*r2 + r1*c2
    t = t1*t2 + K
    return (c, r, t)


def yager_reduce(bbas):
    if not bbas: return (0.0, 0.0, 1.0)
    m = bbas[0]
    for x in bbas[1:]:
        m = yager_combine(m, x)
    return m


def decode_verdict(m, nei_gamma=1.0):
    m_C, m_R, m_theta = m
    v_theta = nei_gamma * m_theta
    if v_theta >= m_C and v_theta >= m_R:
        return NEI
    return "CONFIRMED" if m_C >= m_R else "REJECTED"


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def load_scored_triples(path: str) -> Dict[str, List[Dict]]:
    by_claim = defaultdict(list)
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


NT_TRIPLE_RE = re.compile(r"^\s*(\S+)\s+(\S+)\s+(.+?)\s+\.\s*$")


def load_candidate_triples_nt(path: str) -> List[Dict[str, str]]:
    triples = []
    if not os.path.exists(path):
        return triples
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = NT_TRIPLE_RE.match(line)
            if m:
                s, p, o = m.group(1), m.group(2), m.group(3)
                triples.append({"subject": s.strip(),
                                "predicate": p.strip(),
                                "object": o.strip()})
    return triples


def triple_key(t: Dict) -> str:
    return (t.get("subject", "").strip().lower() + "|"
            + t.get("predicate", "").strip().lower() + "|"
            + t.get("object", "").strip().lower())


def triple_to_text(t: Dict) -> str:
    s = t.get("subject", "").replace("_", " ").strip()
    p = t.get("predicate", "").replace("_", " ").strip()
    o = t.get("object", "").replace("_", " ").strip()
    return f"{s} {p} {o}" if (s and p and o) else ""


def rank_by_cosine(encoder, claim, triples):
    import numpy as np
    if not triples: return []
    texts = [triple_to_text(t) for t in triples]
    valid = [(t, tt) for t, tt in zip(triples, texts) if tt]
    if not valid: return []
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
        description="Option A-full: dense-ranked union with Steiner subgraph + flat Yager."
    )
    parser.add_argument("--scored-triples", required=True)
    parser.add_argument("--gbf-csv", required=True)
    parser.add_argument("--candidate-dir", required=True,
                        help="Directory with matched_triples<CID>_text_embedd.nt files.")
    parser.add_argument("--mode", required=True, choices=["docs", "gold", "answer", "pubhealth"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-k", type=int, default=20,
                        help="Retrieve top-K candidates per claim before union.")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--llm-model", default="gpt-4.1")
    parser.add_argument("--nei-gamma", type=float, default=1.0)
    parser.add_argument("--limit", "--max-claims", dest="limit", type=int, default=0)
    parser.add_argument("--scoring-cache", default=None,
                        help="4-axis LLM scoring cache (JSON).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip LLM calls; novel triples get direction=0 (neutral).")
    parser.add_argument("--debug-samples", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load inputs
    print(f"[a-full mode={args.mode}] loading data", file=sys.stderr)
    scored_by_claim = load_scored_triples(args.scored_triples)
    gbf_data = load_gold_and_vanilla(args.gbf_csv)
    print(f"  {len(scored_by_claim)} claims with scored triples, {len(gbf_data)} gbf rows",
          file=sys.stderr)

    # Encoder
    from qwen_faiss_rag import QwenFaissRAG
    print(f"[a-full] loading {args.embedding_model} (once)", file=sys.stderr)
    t_enc0 = time.time()
    rag = QwenFaissRAG(model_name=args.embedding_model, chunk_size=256, chunk_overlap=0,
                        top_k=args.top_k)
    print(f"  encoder loaded in {time.time()-t_enc0:.1f}s", file=sys.stderr)
    import functools as _ft
    _orig = rag.encoder.encode
    rag.encoder.encode = _ft.partial(_orig, show_progress_bar=False)

    # LLM + 4-axis scorer + cache
    if args.llm_model in ("gpt", "gpt-4.1"):
        from simple_llm_caller_gpt import SimpleLLMCaller
    elif args.llm_model in ("gemma", "gemma-27b"):
        from simple_llm_caller_gemma import SimpleLLMCaller
    else:
        from simple_llm_caller_gpt import SimpleLLMCaller
    llm = None if args.dry_run else SimpleLLMCaller()
    from four_axis_triple_scorer import score_triple_four_axis, load_cache, save_cache
    cache_path = args.scoring_cache or os.path.join(args.output_dir, f"a_full_4axis_cache_{args.mode}.json")
    scoring_cache = load_cache(cache_path) if os.path.exists(cache_path) else {}
    print(f"  loaded {len(scoring_cache)} cached 4-axis scores", file=sys.stderr)

    # Iterate claims
    ordered_cids = list(gbf_data.keys())
    if args.limit > 0:
        ordered_cids = ordered_cids[: args.limit]

    debug_left = args.debug_samples
    t0 = time.time()
    out_rows = []
    n_novel_total = 0
    n_refuting_total = 0
    for i, cid in enumerate(ordered_cids):
        row = gbf_data[cid]
        claim = row["claim"] or "(no claim)"

        # Steiner triples (already 4-axis scored)
        steiner = scored_by_claim.get(cid, [])
        steiner_keys = {triple_key(t) for t in steiner}

        # Pre-Steiner candidates
        cand_path = os.path.join(args.candidate_dir,
            f"matched_triples{cid}_text_embedd.nt")
        candidates = load_candidate_triples_nt(cand_path)

        # Rank + top-K + exclude Steiner overlaps
        novel = []
        if candidates:
            ranked = rank_by_cosine(rag.encoder, claim, candidates)
            for t, sim in ranked[: args.top_k]:
                if triple_key(t) not in steiner_keys:
                    novel.append(t)

        # Score novel triples
        novel_scored = []
        for t in novel:
            ck = f"{cid}||{triple_key(t)}"
            if ck in scoring_cache:
                axis = scoring_cache[ck]
            elif args.dry_run:
                axis = {"direction": 0, "directness": 0, "relevance": 0, "numeric_temporal": "na"}
            else:
                try:
                    axis = score_triple_four_axis(llm, claim,
                        t["subject"], t["predicate"], t["object"])
                except Exception as e:
                    print(f"  scoring error cid={cid}: {e}", file=sys.stderr)
                    axis = {"direction": 0, "directness": 0, "relevance": 0, "numeric_temporal": "na"}
                scoring_cache[ck] = axis
            novel_scored.append((t, axis))

        n_novel_total += len(novel_scored)
        n_refuting = sum(1 for _, a in novel_scored if int(a.get("direction", 0)) < 0)
        n_refuting_total += n_refuting

        # Build BBAs — Steiner (from existing 4-axis) + novel (from new scoring)
        bbas = []
        for t in steiner:
            E, W = refined_ew_from_scored_row(t)
            bbas.append(l2_bba(E, W))
        for t, axis in novel_scored:
            E, W = refined_ew_from_axis_dict(axis)
            bbas.append(l2_bba(E, W))

        root = yager_reduce(bbas) if bbas else (0.0, 0.0, 1.0)
        pure_verdict = decode_verdict(root, nei_gamma=args.nei_gamma)
        vllm = row.get("without_kg_verdict", NEI)
        hyb_verdict = vllm if pure_verdict == NEI else pure_verdict

        if debug_left > 0:
            print(f"[a-full] cid={cid}  n_steiner={len(steiner)}  n_novel={len(novel_scored)}  "
                  f"n_refuting_novel={n_refuting}  m=({root[0]:.3f},{root[1]:.3f},{root[2]:.3f})  "
                  f"pure={pure_verdict}  hyb={hyb_verdict}", file=sys.stderr)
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
            "n_steiner_triples": len(steiner),
            "n_novel_triples": len(novel_scored),
            "n_refuting_novel": n_refuting,
        })

        # Persist scoring cache periodically
        if (i + 1) % 20 == 0:
            save_cache(scoring_cache, cache_path)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(ordered_cids)}  elapsed={time.time()-t0:.1f}s  "
                  f"novel_so_far={n_novel_total}  refuting_novel={n_refuting_total}",
                  file=sys.stderr)

    save_cache(scoring_cache, cache_path)

    # Write Pure + Hybrid CSVs
    ts = time.strftime("%Y%m%d_%H%M%S")
    fieldnames = ["claim_id", "with_kg_verdict", "human_verdict", "answer_verdict",
                  "with_kg_vs_human_is_correct", "without_kg_verdict",
                  "m_C", "m_R", "m_theta",
                  "n_steiner_triples", "n_novel_triples", "n_refuting_novel"]
    for suffix, key in [("", "pure_verdict"), ("_hybrid", "hybrid_verdict")]:
        path = os.path.join(args.output_dir,
            f"kg_comparison_result_{args.mode}_a_full_K{args.top_k}{suffix}_{ts}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in out_rows:
                w.writerow({
                    "claim_id": r["claim_id"],
                    "with_kg_verdict": r[key],
                    "human_verdict": r["human_verdict"],
                    "answer_verdict": r["answer_verdict"],
                    "with_kg_vs_human_is_correct": str(r[key] == r["human_verdict"]),
                    "without_kg_verdict": r["without_kg_verdict"],
                    "m_C": r["m_C"], "m_R": r["m_R"], "m_theta": r["m_theta"],
                    "n_steiner_triples": r["n_steiner_triples"],
                    "n_novel_triples": r["n_novel_triples"],
                    "n_refuting_novel": r["n_refuting_novel"],
                })
        print(f"[a-full] wrote {path}", file=sys.stderr)

    _quick_report(out_rows, args.mode, args.top_k, args.output_dir, ts, args,
                   n_novel_total, n_refuting_total)


def _quick_report(rows, mode, top_k, output_dir, ts, args, n_novel_total, n_refuting_total):
    CLASSES = ("CONFIRMED", "REJECTED", NEI)
    def score(pairs):
        n = len(pairs); corr = sum(1 for p, g in pairs if p == g); macf1 = 0; per = {}
        for cls in CLASSES:
            tp = sum(1 for p, g in pairs if p == cls and g == cls)
            fp = sum(1 for p, g in pairs if p == cls and g != cls)
            fn = sum(1 for p, g in pairs if p != cls and g == cls)
            pr = tp/(tp+fp) if tp+fp else 0
            rc = tp/(tp+fn) if tp+fn else 0
            f = 2*pr*rc/(pr+rc) if pr+rc else 0
            macf1 += f; per[cls] = f
        return {"n": n, "acc": 100*corr/n if n else 0.0, "macF1": 100*macf1/3, "per": per}

    pure = [(r["pure_verdict"], r["human_verdict"]) for r in rows if r["human_verdict"]]
    hyb = [(r["hybrid_verdict"], r["human_verdict"]) for r in rows if r["human_verdict"]]
    m_p = score(pure); m_h = score(hyb)

    # Retrieval addition stats
    n = len(rows)
    n_steiner_mean = sum(r["n_steiner_triples"] for r in rows) / max(n, 1)
    n_novel_mean = sum(r["n_novel_triples"] for r in rows) / max(n, 1)
    n_refuting_mean = sum(r["n_refuting_novel"] for r in rows) / max(n, 1)

    txt = os.path.join(output_dir, f"a_full_metrics_{mode}_K{top_k}_{ts}.txt")
    with open(txt, "w") as f:
        f.write(f"Option A-full metrics — mode={mode}, top_k={top_k}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"LLM: {args.llm_model}   Embedding: {args.embedding_model}\n\n")
        f.write(f"Retrieval addition stats:\n")
        f.write(f"  Mean Steiner triples per claim:      {n_steiner_mean:.1f}\n")
        f.write(f"  Mean novel triples added per claim:  {n_novel_mean:.1f}\n")
        f.write(f"  Mean refuting novel triples added:   {n_refuting_mean:.2f}\n")
        f.write(f"  Total novel triples across all:      {n_novel_total}\n")
        f.write(f"  Total refuting novel triples added:  {n_refuting_total}\n\n")
        for tag, m in [(f"Pure A-full K={top_k}", m_p), (f"Hybrid A-full K={top_k}", m_h)]:
            f.write(f"--- {tag} (n={m['n']}) ---\n")
            f.write(f"  accuracy: {m['acc']:.2f}%\n  macro-F1: {m['macF1']:.2f}%\n")
            for cls in CLASSES:
                short = {"CONFIRMED": "CONF", "REJECTED": "REJ", NEI: "NEI"}[cls]
                f.write(f"    {short:5s} F1 = {100*m['per'][cls]:.2f}%\n")
            f.write("\n")

    print(f"[a-full] wrote metrics: {txt}", file=sys.stderr)
    print(f"  Retrieval addition: avg {n_steiner_mean:.1f} Steiner + {n_novel_mean:.1f} novel"
          f" (of which {n_refuting_mean:.2f} refuting) per claim", file=sys.stderr)
    print(f"  Pure   acc={m_p['acc']:.2f}  macF1={m_p['macF1']:.2f}", file=sys.stderr)
    print(f"  Hybrid acc={m_h['acc']:.2f}  macF1={m_h['macF1']:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
