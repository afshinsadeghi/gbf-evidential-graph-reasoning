#!/usr/bin/env python3
"""
FAISS-RAG-on-triples — controlled RAG baseline over the extracted-triple set
=============================================================================

Fair comparison to Pure H-GBF-DST: SAME INPUT (scored_triples_<mode>_4axis.csv),
different mechanism. Where Pure H-GBF-DST does per-triple 4-axis scoring →
L2 BBAs → Yager combination → arg-max, this baseline:

    (1) Verbalizes each retrieved triple as "subject predicate object."
    (2) Embeds the claim + each triple via a sentence-transformer
    (3) Ranks triples by cosine similarity to the claim
    (4) Keeps top-K
    (5) Feeds the top-K triple texts to the LLM verdict prompt
        (identical to verify_with_kg_direct / LLM-as-judge)

This isolates: dense-retrieval-filter + LLM-verdict-on-triples vs
belief-function-fusion-over-all-triples, with evidence source held
constant.

Also serves as a controlled "conventional RAG on the triples pipeline"
row that resolves the earlier confound where FAISS-RAG on gold/docs
was chunking the LLM-summarized `answer` column rather than the raw
extraction. This version reads from the same extracted-triple CSV
that Pure H-GBF-DST reads.

Output CSV schema matches kg_comparison_result_*.csv so bootstrap CI
consumes it directly.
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
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "rag_baselines"))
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
# Verdict prompt — cloned verbatim from verify_with_kg_direct / LLM-as-judge
# so this baseline is fair against Pure H-GBF-DST on prompt phrasing.
# --------------------------------------------------------------------------

VERDICT_PROMPT = """
        You are an expert at evaluating evidence for claims. Your task is to judge whether a claim
        is true or false based on the knowledge graph triples below.

        Claim: {claim}

        Reference knowledge graph:
        {retrieved_triples}

        Based on this evidence as a whole, determine if the claim is CONFIRMED, REJECTED, or if the
        evidence is conflicting or insufficient to decide (INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE).

        Format your response as follows:

        Analysis:
        [Your analysis of how the evidence as a whole relates to the claim]

        Verdict: [CONFIRMED/REJECTED/INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE]
        """

VERDICT_RE = re.compile(r"Verdict:\s*([^\n]+)", re.IGNORECASE)


def parse_verdict(raw: str) -> str:
    if not raw:
        return NEI
    m = VERDICT_RE.search(raw)
    line = m.group(1).strip().upper() if m else raw.strip().upper()
    if "INSUFFICIENT" in line or "CONFLICTING" in line or line.startswith("NEI"):
        return NEI
    if "CONFIRMED" in line and "REJECTED" not in line:
        return "CONFIRMED"
    if "REJECTED" in line and "CONFIRMED" not in line:
        return "REJECTED"
    return NEI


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
# Top-K retrieval over per-claim triples
# --------------------------------------------------------------------------

def rank_triples(encoder, claim, triples):
    """Return list of (triple, cosine_sim) sorted descending, filtering degenerate triples."""
    import numpy as np
    if not triples: return []
    triple_texts = [triple_to_text(t) for t in triples]
    valid = [(t, tt) for t, tt in zip(triples, triple_texts) if tt]
    if not valid: return []
    triples_v = [v[0] for v in valid]
    texts_v = [v[1] for v in valid]
    q_emb = encoder.encode([claim], convert_to_numpy=True, show_progress_bar=False)
    t_emb = encoder.encode(texts_v, convert_to_numpy=True, show_progress_bar=False)
    q_norm = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-9)
    t_norm = t_emb / (np.linalg.norm(t_emb, axis=1, keepdims=True) + 1e-9)
    sims = (q_norm @ t_norm.T)[0]
    return sorted(zip(triples_v, texts_v, sims.tolist()), key=lambda x: -x[2])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="FAISS-RAG-on-triples: dense retrieval over extracted triples + LLM verdict."
    )
    parser.add_argument("--scored-triples", required=True,
                        help="Same scored_triples_<mode>_4axis.csv as Pure H-GBF-DST uses.")
    parser.add_argument("--gbf-csv", required=True)
    parser.add_argument("--mode", required=True,
                        choices=["docs", "gold", "answer", "pubhealth"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2",
                        help="Sentence-transformer for triple ranking. Default: fast MiniLM.")
    parser.add_argument("--top-k", type=int, default=10,
                        help="Retrieve top-K triples per claim; feed to LLM verdict.")
    parser.add_argument("--llm-model", default="gpt-4.1")
    parser.add_argument("--limit", "--max-claims", dest="limit", type=int, default=0)
    parser.add_argument("--cache-file", type=str, default=None,
                        help="Cache LLM verdicts per (claim_id, top-K triple set).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-samples", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[faiss-triples mode={args.mode}] loading data", file=sys.stderr)
    triples_by_claim = load_scored_triples(args.scored_triples)
    gbf_data = load_gold_and_vanilla(args.gbf_csv)
    print(f"  {len(triples_by_claim)} claims with triples, {len(gbf_data)} gbf rows",
          file=sys.stderr)

    # Encoder ONCE
    from qwen_faiss_rag import QwenFaissRAG
    print(f"[faiss-triples] loading {args.embedding_model} (once)", file=sys.stderr)
    t_enc0 = time.time()
    rag = QwenFaissRAG(model_name=args.embedding_model, chunk_size=256, chunk_overlap=0,
                        top_k=args.top_k)
    print(f"  encoder loaded in {time.time()-t_enc0:.1f}s", file=sys.stderr)
    # Silence per-batch tqdm
    import functools as _ft
    _orig = rag.encoder.encode
    rag.encoder.encode = _ft.partial(_orig, show_progress_bar=False)

    # LLM
    caller = None if args.dry_run else _import_llm_caller(args.llm_model)()

    # Cache: (claim_id, sorted top-K triple texts) → verdict_raw
    cache: Dict[str, str] = {}
    cache_file = args.cache_file or os.path.join(
        args.output_dir, f"faiss_triples_cache_{args.mode}_K{args.top_k}.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                cache = json.load(f)
            print(f"  loaded {len(cache)} cached verdicts", file=sys.stderr)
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

        ranked = rank_triples(rag.encoder, claim, triples)
        top = ranked[: args.top_k]
        selected_texts = [tt for _, tt, _ in top]

        # Cache key
        formatted = "\n".join(f"[{j+1}] {tt}." for j, tt in enumerate(selected_texts))
        cache_key = f"{cid}||{formatted[:200]}||{len(selected_texts)}"

        if cache_key in cache:
            verdict_raw = cache[cache_key]
        elif args.dry_run or not selected_texts:
            verdict_raw = "Verdict: INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
            cache[cache_key] = verdict_raw
        else:
            prompt = VERDICT_PROMPT.format(claim=claim, retrieved_triples=formatted)
            try:
                verdict_raw = caller.call(prompt)
            except Exception as e:
                verdict_raw = f"ERROR: {e}"
            cache[cache_key] = verdict_raw

        pred = parse_verdict(verdict_raw)
        vllm = row.get("without_kg_verdict", NEI)
        hyb_pred = vllm if pred == NEI else pred

        if debug_left > 0:
            print(f"[faiss-triples] cid={cid}  n_all={len(triples)}  n_top={len(selected_texts)}  "
                  f"verdict={pred}", file=sys.stderr)
            debug_left -= 1

        out_rows.append({
            "claim_id": cid,
            "human_verdict": row["human_verdict"],
            "answer_verdict": row.get("answer_verdict", ""),
            "without_kg_verdict": row["without_kg_verdict"],
            "pure_verdict": pred,
            "hybrid_verdict": hyb_pred,
            "n_all_triples": len(triples),
            "n_top_k": len(selected_texts),
        })

        if (i + 1) % 25 == 0:
            with open(cache_file, "w") as f:
                json.dump(cache, f)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(ordered_cids)}  elapsed={time.time()-tstart:.1f}s",
                  file=sys.stderr)

    with open(cache_file, "w") as f:
        json.dump(cache, f)

    # Emit Pure + Hybrid CSVs
    ts = time.strftime("%Y%m%d_%H%M%S")
    fieldnames = ["claim_id", "with_kg_verdict", "human_verdict", "answer_verdict",
                  "with_kg_vs_human_is_correct", "without_kg_verdict",
                  "n_all_triples", "n_top_k"]
    for suffix, key in [("", "pure_verdict"), ("_hybrid", "hybrid_verdict")]:
        path = os.path.join(args.output_dir,
            f"kg_comparison_result_{args.mode}_faiss_triples_K{args.top_k}{suffix}_{ts}.csv")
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
                    "n_all_triples": r["n_all_triples"],
                    "n_top_k": r["n_top_k"],
                })
        print(f"[faiss-triples] wrote {path}", file=sys.stderr)

    _quick_report(out_rows, args.mode, args.top_k, args.output_dir, ts, args)


def _quick_report(rows, mode, top_k, output_dir, ts, args):
    CLASSES = ("CONFIRMED", "REJECTED", NEI)
    def score(pairs):
        n = len(pairs); corr = sum(1 for p,g in pairs if p==g); macf1=0; per={}
        for cls in CLASSES:
            tp = sum(1 for p,g in pairs if p==cls and g==cls)
            fp = sum(1 for p,g in pairs if p==cls and g!=cls)
            fn = sum(1 for p,g in pairs if p!=cls and g==cls)
            pr = tp/(tp+fp) if tp+fp else 0
            rc = tp/(tp+fn) if tp+fn else 0
            f = 2*pr*rc/(pr+rc) if pr+rc else 0
            macf1 += f; per[cls] = f
        return {"n":n,"acc":100*corr/n if n else 0.0,"macF1":100*macf1/3,"per":per}

    pure = [(r["pure_verdict"], r["human_verdict"]) for r in rows if r["human_verdict"]]
    hyb  = [(r["hybrid_verdict"], r["human_verdict"]) for r in rows if r["human_verdict"]]
    m_p = score(pure); m_h = score(hyb)

    n_all = [r["n_all_triples"] for r in rows]
    n_top = [r["n_top_k"] for r in rows]
    txt = os.path.join(output_dir, f"faiss_triples_metrics_{mode}_K{top_k}_{ts}.txt")
    with open(txt, "w") as f:
        f.write(f"FAISS-RAG-on-triples metrics — mode={mode}, top_k={top_k}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"LLM: {args.llm_model}   Embedding: {args.embedding_model}\n")
        f.write(f"Retrieval: avg {sum(n_all)/max(len(n_all),1):.1f} triples per claim → "
                f"top-{top_k} (avg {sum(n_top)/max(len(n_top),1):.1f} selected)\n\n")
        for tag, m in [(f"Pure FAISS-RAG-on-triples K={top_k}", m_p),
                        (f"Hybrid FAISS-RAG-on-triples K={top_k}", m_h)]:
            f.write(f"--- {tag} (n={m['n']}) ---\n")
            f.write(f"  accuracy: {m['acc']:.2f}%\n  macro-F1: {m['macF1']:.2f}%\n")
            for cls in CLASSES:
                short = {"CONFIRMED":"CONF","REJECTED":"REJ",NEI:"NEI"}[cls]
                f.write(f"    {short:5s} F1 = {100*m['per'][cls]:.2f}%\n")
            f.write("\n")

    print(f"[faiss-triples] wrote metrics: {txt}", file=sys.stderr)
    print(f"  Pure   acc={m_p['acc']:.2f}  macF1={m_p['macF1']:.2f}", file=sys.stderr)
    print(f"  Hybrid acc={m_h['acc']:.2f}  macF1={m_h['macF1']:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
