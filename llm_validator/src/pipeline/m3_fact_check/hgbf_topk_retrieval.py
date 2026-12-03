#!/usr/bin/env python3
"""
H-GBF-DST with Top-K Retrieval — targets Yager noise accumulation
==================================================================

Hypothesis (from the FAISS-RAG comparison): H-GBF-DST loses macF1 to
FAISS-RAG on gold and docs because Yager combination accumulates weak
positive mass across many low-relevance triples, producing confident
wrong CONFIRMED commits. FAISS-RAG's top-K embedding retrieval avoids
this by feeding only the K most-relevant triples to the verdict step.

This script imports the FAISS retrieval mechanism into H-GBF-DST's
L2-BBA + Yager pipeline:

  (1) For each claim: embed claim + all its scored triples via
      QwenFaissRAG's encoder
  (2) Rank triples by cosine similarity to claim
  (3) Keep only top-K
  (4) Build L2 BBAs from the top-K's existing 4-axis scores
  (5) Yager-combine → argmax with abstention

Compared to Pure H-GBF-DST: same primary scoring, same L2 formula,
same Yager, same argmax — ONLY the input triple set changes (top-K
instead of all-thr060).

Same output CSV schema as kg_comparison_result_*_hgbf_dst.csv so
bootstrap CI consumes it directly.

Usage: single-mode or multi-mode via --modes.
"""

from __future__ import annotations
import argparse
import csv
import json
import os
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
# 4-axis refined (E, W) + L2 BBA + Yager (all identical to Pure H-GBF-DST)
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


def yager_combine(m1, m2):
    c1, r1, t1 = m1; c2, r2, t2 = m2
    c = c1*c2 + c1*t2 + t1*c2
    r = r1*r2 + r1*t2 + t1*r2
    K = c1*r2 + r1*c2
    t = t1*t2 + K
    return (c, r, t)


def yager_reduce(bbas):
    if not bbas: return (0.0, 0.0, 1.0)
    result = bbas[0]
    for m in bbas[1:]:
        result = yager_combine(result, m)
    return result


def decode_verdict(m, nei_gamma=1.0):
    m_C, m_R, m_theta = m
    v_theta = nei_gamma * m_theta
    if v_theta >= m_C and v_theta >= m_R:
        return NEI
    return "CONFIRMED" if m_C >= m_R else "REJECTED"


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def load_scored_triples(path):
    by_claim = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            cid = r.get("claim_id", "").strip()
            if cid:
                by_claim[cid].append(r)
    return dict(by_claim)


def load_gold_and_vanilla(gbf_csv):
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


def triple_to_text(t):
    s = t.get("subject", "").replace("_", " ").strip()
    p = t.get("predicate", "").replace("_", " ").strip()
    o = t.get("object", "").replace("_", " ").strip()
    return f"{s} {p} {o}" if (s and p and o) else ""


# --------------------------------------------------------------------------
# Top-K retrieval via QwenFaissRAG's encoder
# --------------------------------------------------------------------------

def rank_triples_by_similarity(encoder, claim, triples):
    """Return list of (triple, cosine_sim) sorted descending."""
    import numpy as np
    if not triples: return []
    triple_texts = [triple_to_text(t) for t in triples]
    valid = [(t, tt) for t, tt in zip(triples, triple_texts) if tt]
    if not valid: return []
    triples_v = [v[0] for v in valid]
    texts_v = [v[1] for v in valid]
    q_emb = encoder.encode([claim], convert_to_numpy=True, show_progress_bar=False)
    t_emb = encoder.encode(texts_v, convert_to_numpy=True, show_progress_bar=False)
    # Normalize for cosine
    q_norm = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-9)
    t_norm = t_emb / (np.linalg.norm(t_emb, axis=1, keepdims=True) + 1e-9)
    sims = (q_norm @ t_norm.T)[0]  # shape (n_triples,)
    ranked = sorted(zip(triples_v, sims.tolist()), key=lambda x: -x[1])
    return ranked


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="H-GBF-DST with Top-K embedding retrieval — targets Yager noise accumulation."
    )
    parser.add_argument("--scored-triples", required=True)
    parser.add_argument("--gbf-csv", required=True)
    parser.add_argument("--mode", required=True, choices=["docs", "gold", "answer", "pubhealth"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-k", type=int, default=5,
                        help="Retain top-K triples per claim by cosine similarity to claim.")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2",
                        help="Sentence-transformer for triple ranking. Default: fast MiniLM.")
    parser.add_argument("--nei-gamma", type=float, default=1.0)
    parser.add_argument("--limit", "--max-claims", dest="limit", type=int, default=0)
    parser.add_argument("--cache-file", type=str, default=None,
                        help="Cache the top-K selection per claim so re-runs skip embedding.")
    parser.add_argument("--debug-samples", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load inputs
    print(f"[topk mode={args.mode}] loading data", file=sys.stderr)
    triples_by_claim = load_scored_triples(args.scored_triples)
    gbf_data = load_gold_and_vanilla(args.gbf_csv)
    print(f"  loaded {len(triples_by_claim)} claims with triples, {len(gbf_data)} gbf rows",
          file=sys.stderr)

    # Encoder (once)
    from qwen_faiss_rag import QwenFaissRAG
    print(f"[topk] loading embedding model {args.embedding_model} (once)", file=sys.stderr)
    t0 = time.time()
    rag = QwenFaissRAG(model_name=args.embedding_model, chunk_size=256, chunk_overlap=0, top_k=args.top_k)
    print(f"  encoder loaded in {time.time()-t0:.1f}s", file=sys.stderr)
    # Silence per-batch tqdm
    import functools as _ft
    _orig = rag.encoder.encode
    rag.encoder.encode = _ft.partial(_orig, show_progress_bar=False)

    # Cache
    cache = {}
    cache_file = args.cache_file or os.path.join(
        args.output_dir, f"topk_cache_{args.mode}_K{args.top_k}.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                cache = json.load(f)
            print(f"  loaded {len(cache)} cached top-K selections", file=sys.stderr)
        except Exception as e:
            print(f"  cache load failed: {e}", file=sys.stderr)

    ordered_cids = list(gbf_data.keys())
    if args.limit > 0:
        ordered_cids = ordered_cids[: args.limit]

    debug_left = args.debug_samples
    tstart = time.time()
    out_rows = []
    for i, cid in enumerate(ordered_cids):
        row = gbf_data[cid]
        claim = row["claim"] or "(no claim)"
        triples = triples_by_claim.get(cid, [])

        # Rank + select top-K (via cache if available)
        if cid in cache and len(cache[cid]) == min(args.top_k, len(triples)):
            selected_indices = cache[cid]
            selected = [triples[i] for i in selected_indices if 0 <= i < len(triples)]
        else:
            ranked = rank_triples_by_similarity(rag.encoder, claim, triples)
            selected = [t for t, _ in ranked[:args.top_k]]
            # Store indices (matching order in triples_by_claim[cid]) for reproducibility
            selected_indices = [triples.index(t) for t in selected if t in triples]
            cache[cid] = selected_indices

        # Build BBAs and Yager-combine
        bbas = []
        for t in selected:
            E, W = refined_ew(t)
            bbas.append(l2_bba(E, W))
        root = yager_reduce(bbas) if bbas else (0.0, 0.0, 1.0)
        pure_verdict = decode_verdict(root, nei_gamma=args.nei_gamma)

        # Hybrid
        vllm = row.get("without_kg_verdict", NEI)
        hyb_verdict = vllm if pure_verdict == NEI else pure_verdict

        if debug_left > 0:
            print(f"[topk] cid={cid}  n_all={len(triples)}  n_selected={len(selected)}  "
                  f"m=({root[0]:.3f},{root[1]:.3f},{root[2]:.3f})  pure={pure_verdict}  hyb={hyb_verdict}",
                  file=sys.stderr)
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
            "n_all_triples": len(triples),
            "n_selected": len(selected),
        })

        if (i + 1) % 50 == 0:
            with open(cache_file, "w") as f:
                json.dump(cache, f)
            print(f"  {i+1}/{len(ordered_cids)}  elapsed={time.time()-tstart:.1f}s",
                  file=sys.stderr)

    # Final cache save
    with open(cache_file, "w") as f:
        json.dump(cache, f)

    # Write Pure + Hybrid CSVs
    ts = time.strftime("%Y%m%d_%H%M%S")
    for suffix, verdict_key in [("", "pure_verdict"), ("_hybrid", "hybrid_verdict")]:
        path = os.path.join(args.output_dir,
            f"kg_comparison_result_{args.mode}_hgbf_topk{args.top_k}{suffix}_{ts}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "claim_id", "with_kg_verdict", "human_verdict", "answer_verdict",
                "with_kg_vs_human_is_correct", "without_kg_verdict",
                "m_C", "m_R", "m_theta", "n_all_triples", "n_selected"])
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
                    "n_all_triples": r["n_all_triples"], "n_selected": r["n_selected"],
                })
        print(f"[topk] wrote {path}", file=sys.stderr)

    _quick_report(out_rows, args.mode, args.top_k, args.output_dir, ts)


def _quick_report(rows, mode, top_k, output_dir, ts):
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

    # Triple selection stats
    n_all = [r["n_all_triples"] for r in rows]
    n_sel = [r["n_selected"] for r in rows]
    avg_all = sum(n_all)/max(len(n_all),1)
    avg_sel = sum(n_sel)/max(len(n_sel),1)

    txt = os.path.join(output_dir, f"hgbf_topk{top_k}_metrics_{mode}_{ts}.txt")
    with open(txt, "w") as f:
        f.write(f"H-GBF-DST + Top-K retrieval metrics — mode={mode}, K={top_k}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Retrieval stats: avg {avg_all:.1f} triples per claim → filtered to top-{top_k} (avg {avg_sel:.1f})\n\n")
        for tag, m in [(f"Pure H-GBF-topK{top_k}", m_p), (f"Hybrid H-GBF-topK{top_k}", m_h)]:
            f.write(f"--- {tag} (n={m['n']}) ---\n")
            f.write(f"  accuracy: {m['acc']:.2f}%\n  macro-F1: {m['macF1']:.2f}%\n")
            for cls in CLASSES:
                short = {"CONFIRMED": "CONF", "REJECTED": "REJ", NEI: "NEI"}[cls]
                f.write(f"    {short:5s} F1 = {100*m['per'][cls]:.2f}%\n")
            f.write("\n")

    print(f"[topk] wrote metrics: {txt}", file=sys.stderr)
    print(f"  Retrieval: avg {avg_all:.1f} → top-{top_k} ({avg_sel:.1f} selected)", file=sys.stderr)
    print(f"  Pure   acc={m_p['acc']:.2f}  macF1={m_p['macF1']:.2f}", file=sys.stderr)
    print(f"  Hybrid acc={m_h['acc']:.2f}  macF1={m_h['macF1']:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
