#!/usr/bin/env python3
"""
Conventional dense-retrieval RAG baseline for fact-checking
============================================================

Uses the project's existing QwenFaissRAG (rag_baselines/qwen_faiss_rag.py) as a
conventional-RAG counterpart to the KG-based pipeline. For each claim:

    (1) Load the claim's per-claim evidence text
        - AVeriTeC (docs/gold/answer): the `answer` column from the primary
          kg_comparison_result_*_dst_*.csv (LLM-generated answer for that mode)
        - PubHealth: the `main_text` column from data/PUBHEALTH/test.tsv,
          joined by claim_id
    (2) Chunk the evidence via QwenFaissRAG's SlidingWindow chunker
    (3) Embed chunks with a sentence-transformer, build a per-claim FAISS index
    (4) Query with the claim, retrieve top-k chunks
    (5) LLM-judge the claim given the retrieved chunks as evidence

The verdict prompt CLONES kg_comparison_verifier.verify_with_kg_direct
verbatim (only {formatted_triples} → {retrieved_chunks}), so the comparison
against Vanilla-LLM, LLM-as-judge, and H-GBF-DST is fair on prompt phrasing.

Output CSV matches the kg_comparison_result_*_hgbf_dst.csv schema so
run_pairwise_bootstrap_ci.py consumes it directly.

Notes on design
---------------
* The chunker treats evidence per-claim. When the evidence is short (typical
  for AVeriTeC answer/gold/docs), the retrieved top-k covers most or all of
  the evidence anyway — that's the honest behavior of a conventional RAG
  in this regime. For PubHealth main_text (long articles), chunking + top-k
  is where FAISS retrieval actually earns its keep.
* Embedding model is configurable via --embedding-model; default is
  all-MiniLM-L6-v2 for speed. Use Qwen/Qwen3-Embedding-4B for a strong-model
  baseline (slower).

Usage
-----
    # Single mode
    python faiss_rag_baseline.py \\
        --gbf-csv .../scores_averitec_thr060/gold/kg_comparison_result_gold_dst_*.csv \\
        --mode gold --output-dir /tmp/faiss_rag_gold --limit 10

    # All four datasets via shell wrapper (run_faiss_rag_baseline.sh)
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

# Local imports — same pattern as run_hgbf_dst.py + graphrag_summary_baseline.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "rag_baselines"))

# Increase csv field size limit for PubHealth (main_text can be long)
csv.field_size_limit(sys.maxsize)


def _import_llm_caller(name: str):
    if name in ("gpt", "gpt-4.1"):
        from simple_llm_caller_gpt import SimpleLLMCaller
    elif name in ("gemma", "gemma-27b"):
        from simple_llm_caller_gemma import SimpleLLMCaller
    elif name in ("qwen",):
        from simple_llm_caller_qwen import SimpleLLMCaller
    elif name in ("llama", "llama-70b"):
        from simple_llm_caller_lamma import SimpleLLMCaller
    else:
        from simple_llm_caller_gpt import SimpleLLMCaller
    return SimpleLLMCaller


# --------------------------------------------------------------------------
# Verdict prompt (verbatim clone of verify_with_kg_direct up to substitution)
# --------------------------------------------------------------------------

VERDICT_PROMPT = """
        You are an expert at evaluating evidence for claims. Your task is to judge whether a claim
        is true or false based on the knowledge graph triples below.

        Claim: {claim}

        Reference knowledge graph:
        {retrieved_chunks}

        Based on this evidence as a whole, determine if the claim is CONFIRMED, REJECTED, or if the
        evidence is conflicting or insufficient to decide (INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE).

        Format your response as follows:

        Analysis:
        [Your analysis of how the evidence as a whole relates to the claim]

        Verdict: [CONFIRMED/REJECTED/INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE]
        """

VERDICT_RE = re.compile(r"Verdict:\s*([^\n]+)", re.IGNORECASE)
NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


def parse_verdict(raw: str) -> str:
    """Parse Analysis/Verdict format. Any parse failure → NEI (never polar)."""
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
# Evidence loaders (per dataset)
# --------------------------------------------------------------------------

def load_averitec_evidence(gbf_csv: str) -> Dict[str, Dict[str, str]]:
    """Load per-claim evidence from the primary DST CSV.
    Returns {claim_id: {claim, evidence, human_verdict, without_kg_verdict, answer_verdict}}
    """
    out = {}
    with open(gbf_csv, newline="") as f:
        for r in csv.DictReader(f):
            cid = r["claim_id"].strip()
            out[cid] = {
                "claim": r.get("claim", "").strip(),
                "evidence": r.get("answer", "").strip(),
                "human_verdict": r.get("human_verdict", "").strip(),
                "without_kg_verdict": r.get("without_kg_verdict", "").strip(),
                "answer_verdict": r.get("answer_verdict", "").strip(),
            }
    return out


def _normalize_claim_text(s: str) -> str:
    """Normalize claim text for cross-file matching (whitespace, case)."""
    return " ".join((s or "").strip().split()).lower()


def load_pubhealth_evidence(gbf_csv: str, pubhealth_tsv: str) -> Dict[str, Dict[str, str]]:
    """PubHealth: read the gbf_csv for the eval subset + gold, but use
    the main_text from PUBHEALTH/test.tsv as the RAG corpus per claim.

    IMPORTANT: test.tsv and the DST CSV use DIFFERENT claim_id spaces
    (test.tsv keeps original PubHealth IDs like '33456'; DST CSV uses
    evaluation-subset row indices like '479'). We join by claim TEXT,
    not claim_id, and fall back to the answer column only if the claim
    text has no test.tsv match (which the runtime guard flags as error).
    """
    # 1. Build main_text lookup by NORMALIZED CLAIM TEXT from test.tsv
    main_text_by_claim: Dict[str, str] = {}
    with open(pubhealth_tsv, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            claim_norm = _normalize_claim_text(r.get("claim", ""))
            if claim_norm:
                main_text_by_claim[claim_norm] = r.get("main_text", "").strip()

    # 2. Read gbf_csv, join by claim text
    out = {}
    n_matched = 0
    n_fallback = 0
    with open(gbf_csv, newline="") as f:
        for r in csv.DictReader(f):
            cid = r["claim_id"].strip()
            claim_text = r.get("claim", "").strip()
            claim_norm = _normalize_claim_text(claim_text)
            evidence = main_text_by_claim.get(claim_norm, "").strip()
            if evidence:
                n_matched += 1
            else:
                # No main_text match — fall back to answer column (guard will catch)
                evidence = r.get("answer", "").strip()
                n_fallback += 1
            out[cid] = {
                "claim": claim_text,
                "evidence": evidence,
                "human_verdict": r.get("human_verdict", "").strip(),
                "without_kg_verdict": r.get("without_kg_verdict", "").strip(),
                "answer_verdict": r.get("answer_verdict", "").strip(),
            }
    print(f"[pubhealth] claim-text join: matched {n_matched}, fallback {n_fallback}",
          file=sys.stderr)
    return out


# --------------------------------------------------------------------------
# Per-claim FAISS retrieval
# --------------------------------------------------------------------------

def retrieve_for_claim(
    rag,                # pre-built QwenFaissRAG instance (encoder loaded once)
    claim: str,
    evidence_text: str,
) -> List[str]:
    """Retrieve top-k chunks over per-claim evidence using a shared rag instance.
    Resets the FAISS index + chunks between claims — encoder is reused."""
    if not evidence_text or not evidence_text.strip():
        return []
    try:
        # Reset per-claim state (FAISS index + chunks), keep encoder loaded
        rag.index.reset()
        rag.chunks = []
        chunks = rag.chunk_documents([evidence_text])
        if not chunks:
            return []
        rag.index_chunks(chunks)
        retrieved = rag.retrieve(claim)
        return retrieved or []
    except Exception as e:
        print(f"  RAG error for claim {claim[:60]!r}: {e}", file=sys.stderr)
        return []


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Conventional dense-retrieval RAG baseline (QwenFaissRAG + FAISS)."
    )
    parser.add_argument("--gbf-csv", type=str, required=True,
                        help="Path to primary DST CSV (claim + answer + human_verdict).")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["docs", "gold", "answer", "pubhealth"])
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--pubhealth-tsv", type=str, default=None,
                        help="Path to data/PUBHEALTH/test.tsv (required for --mode pubhealth).")
    # RAG hyperparameters
    parser.add_argument("--embedding-model", type=str, default="all-MiniLM-L6-v2",
                        help="Sentence-transformer model. Default: all-MiniLM-L6-v2 (fast). "
                             "Use Qwen/Qwen3-Embedding-4B for stronger embeddings.")
    parser.add_argument("--chunk-size", type=int, default=256,
                        help="Character-based chunk size passed to QwenFaissRAG.")
    parser.add_argument("--chunk-overlap", type=int, default=64,
                        help="Chunk overlap in characters.")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Retrieve top-K chunks per claim.")
    # LLM
    parser.add_argument("--llm-model", type=str, default="gpt-4.1")
    # Runtime
    parser.add_argument("--limit", "--max-claims", dest="limit", type=int, default=0,
                        help="Process only first N claims (0 = all).")
    parser.add_argument("--cache-file", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip LLM calls, force NEI. Verifies paths + retrieval.")
    parser.add_argument("--debug-samples", type=int, default=3)
    parser.add_argument("--save-retrieved", action="store_true",
                        help="Save per-claim retrieved chunks to disk (for inspection).")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Import QwenFaissRAG lazily so the script can be sourced without heavy deps
    try:
        from qwen_faiss_rag import QwenFaissRAG
    except ImportError as e:
        print(f"ERROR: could not import QwenFaissRAG (sentence-transformers/faiss missing?): {e}",
              file=sys.stderr)
        sys.exit(1)

    # Build QwenFaissRAG ONCE (heavy model load) — reused across all claims
    print(f"[faiss-rag] loading embedding model: {args.embedding_model} (once)",
          file=sys.stderr)
    t_enc0 = time.time()
    rag = QwenFaissRAG(
        model_name=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
    )
    print(f"  encoder loaded in {time.time()-t_enc0:.1f}s", file=sys.stderr)

    # Silence sentence-transformers' per-batch tqdm progress bar (two per claim,
    # thousands of claims → wall of noise). Monkey-patch the encoder to always
    # pass show_progress_bar=False; the underlying computation is unchanged.
    import functools as _ft
    _orig_encode = rag.encoder.encode
    rag.encoder.encode = _ft.partial(_orig_encode, show_progress_bar=False)

    # Load evidence
    print(f"[faiss-rag mode={args.mode}] loading evidence...", file=sys.stderr)
    if args.mode == "pubhealth":
        if not args.pubhealth_tsv:
            print("ERROR: --pubhealth-tsv is required for --mode pubhealth", file=sys.stderr)
            sys.exit(1)
        data = load_pubhealth_evidence(args.gbf_csv, args.pubhealth_tsv)
    else:
        data = load_averitec_evidence(args.gbf_csv)
    print(f"  loaded {len(data)} claims", file=sys.stderr)

    # SANITY CHECK — catches the label-leak class of bugs (main_text lookup
    # silently failing, falling back to answer column which for PubHealth
    # contains the label). If mean evidence length is < 100 chars on
    # PubHealth, something is wrong; abort rather than write bogus results.
    if args.mode == "pubhealth" and data:
        _lens = [len(v.get("evidence", "") or "") for v in data.values()]
        _mean_len = sum(_lens) / max(len(_lens), 1)
        if _mean_len < 100:
            print(f"ERROR: PubHealth evidence mean length is {_mean_len:.1f} chars — "
                  f"main_text lookup likely failed (claim_id mismatch or wrong tsv path). "
                  f"Aborting to prevent label leak from the answer-column fallback.",
                  file=sys.stderr)
            print(f"  --pubhealth-tsv was: {args.pubhealth_tsv}", file=sys.stderr)
            print(f"  Sample evidence values: "
                  f"{[list(data.values())[i].get('evidence','')[:40] for i in range(min(3, len(data)))]}",
                  file=sys.stderr)
            sys.exit(1)

    # LLM caller
    LLMCallerCls = _import_llm_caller(args.llm_model)
    caller = None if args.dry_run else LLMCallerCls()

    # Cache
    cache: Dict[str, Dict] = {}
    cache_file = args.cache_file or os.path.join(
        args.output_dir, f"faiss_rag_cache_{args.mode}.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                cache = json.load(f)
            print(f"  loaded {len(cache)} cached predictions", file=sys.stderr)
        except Exception as e:
            print(f"  cache load failed: {e}", file=sys.stderr)

    retrieved_dir = None
    if args.save_retrieved:
        retrieved_dir = os.path.join(args.output_dir, f"retrieved_chunks_{args.mode}")
        os.makedirs(retrieved_dir, exist_ok=True)

    # Iterate claims
    ordered_cids = list(data.keys())
    if args.limit > 0:
        ordered_cids = ordered_cids[: args.limit]

    debug_left = args.debug_samples
    t0 = time.time()
    out_rows: List[Dict[str, str]] = []
    for i, cid in enumerate(ordered_cids):
        row = data[cid]
        claim = row["claim"]
        evidence = row["evidence"]

        if cid in cache:
            pred = cache[cid]
        else:
            retrieved = retrieve_for_claim(rag, claim=claim, evidence_text=evidence)
            formatted_chunks = "\n\n".join(
                f"[Chunk {j+1}] {c.strip()}" for j, c in enumerate(retrieved))
            if not formatted_chunks:
                formatted_chunks = "(no retrieved evidence)"

            if args.dry_run:
                verdict_raw = "Verdict: INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
            else:
                q = VERDICT_PROMPT.format(claim=claim, retrieved_chunks=formatted_chunks)
                try:
                    verdict_raw = caller.call(q)
                except Exception as e:
                    verdict_raw = f"ERROR: {e}"

            pred = {
                "verdict_raw": verdict_raw,
                "verdict": parse_verdict(verdict_raw),
                "n_chunks_retrieved": len(retrieved),
                "n_evidence_chars": len(evidence or ""),
            }
            cache[cid] = pred

            if retrieved_dir and not args.dry_run:
                with open(os.path.join(retrieved_dir, f"claim_{cid}.txt"), "w") as f:
                    f.write(f"CLAIM: {claim}\n\n")
                    f.write(f"EVIDENCE ({len(evidence or '')} chars):\n{evidence[:2000]}\n\n")
                    f.write(f"RETRIEVED TOP-{args.top_k} CHUNKS:\n")
                    for j, c in enumerate(retrieved):
                        f.write(f"[Chunk {j+1}]\n{c}\n\n")
                    f.write(f"RAW VERDICT:\n{verdict_raw}\n\nPARSED: {pred['verdict']}\n")

        if debug_left > 0:
            print(f"[faiss-rag] cid={cid}", file=sys.stderr)
            print(f"  claim: {claim[:120]}", file=sys.stderr)
            print(f"  n_chunks={pred['n_chunks_retrieved']}  verdict={pred['verdict']}",
                  file=sys.stderr)
            debug_left -= 1

        out_rows.append({
            "claim_id": cid,
            "human_verdict": row["human_verdict"],
            "answer_verdict": row.get("answer_verdict", ""),
            "without_kg_verdict": row["without_kg_verdict"],
            "with_kg_verdict": pred["verdict"],
            "with_kg_vs_human_is_correct": str(pred["verdict"] == row["human_verdict"]),
            "n_chunks_retrieved": pred["n_chunks_retrieved"],
            "n_evidence_chars": pred["n_evidence_chars"],
        })

        if (i + 1) % 25 == 0:
            with open(cache_file, "w") as f:
                json.dump(cache, f)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(ordered_cids)}  elapsed={time.time()-t0:.1f}s",
                  file=sys.stderr)

    with open(cache_file, "w") as f:
        json.dump(cache, f)

    # Write predictions CSV
    ts = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(
        args.output_dir,
        f"kg_comparison_result_{args.mode}_faiss_rag_{ts}.csv",
    )
    fieldnames = ["claim_id", "with_kg_verdict", "human_verdict", "answer_verdict",
                  "with_kg_vs_human_is_correct", "without_kg_verdict",
                  "n_chunks_retrieved", "n_evidence_chars"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"[faiss-rag mode={args.mode}] wrote predictions: {csv_path}", file=sys.stderr)

    _quick_report(out_rows, args.mode, args.output_dir, ts, args)


def _quick_report(rows, mode: str, output_dir: str, ts: str, args):
    CLASSES = ("CONFIRMED", "REJECTED", "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE")
    pairs = [(r["with_kg_verdict"].strip(), r["human_verdict"].strip()) for r in rows
             if r["human_verdict"].strip()]
    n = len(pairs)
    if n == 0:
        print("  no valid rows for metrics", file=sys.stderr); return
    correct = sum(1 for p, g in pairs if p == g)
    macf1 = 0.0; per_cls = {}
    for cls in CLASSES:
        tp = sum(1 for p, g in pairs if p == cls and g == cls)
        fp = sum(1 for p, g in pairs if p == cls and g != cls)
        fn = sum(1 for p, g in pairs if p != cls and g == cls)
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        macf1 += f1
        per_cls[cls] = {"P": pr, "R": rc, "F1": f1, "tp": tp, "fp": fp, "fn": fn}
    macf1 /= 3.0
    acc = correct / n

    # Retrieval stats
    n_no_chunks = sum(1 for r in rows if r.get("n_chunks_retrieved", 0) == 0)
    avg_chars = sum(r.get("n_evidence_chars", 0) for r in rows) / max(len(rows), 1)

    txt_path = os.path.join(output_dir, f"faiss_rag_metrics_{mode}_{ts}.txt")
    with open(txt_path, "w") as f:
        f.write(f"FAISS-RAG baseline metrics — mode={mode}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total claims evaluated: {n}\n")
        f.write(f"Embedding model: {args.embedding_model}\n")
        f.write(f"chunk_size={args.chunk_size}  chunk_overlap={args.chunk_overlap}  top_k={args.top_k}\n\n")
        f.write(f"Retrieval stats:\n")
        f.write(f"  claims with 0 chunks retrieved: {n_no_chunks} ({100*n_no_chunks/max(n,1):.1f}%)\n")
        f.write(f"  avg evidence length (chars):    {avg_chars:.0f}\n\n")
        f.write(f"Accuracy: {100*acc:.2f}%\n")
        f.write(f"Macro-F1: {100*macf1:.2f}%\n\n")
        for cls, m in per_cls.items():
            f.write(f"  {cls:40s}  P={100*m['P']:6.2f}%  R={100*m['R']:6.2f}%  "
                    f"F1={100*m['F1']:6.2f}%   (tp={m['tp']}, fp={m['fp']}, fn={m['fn']})\n")
    print(f"  wrote metrics: {txt_path}", file=sys.stderr)
    print(f"  Accuracy: {100*acc:.2f}%   Macro-F1: {100*macf1:.2f}%", file=sys.stderr)


if __name__ == "__main__":
    main()
