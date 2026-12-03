#!/usr/bin/env python3
"""
NLI-based DST atomic scorer + Yager fusion (next-paper experiment)
===================================================================

Off-the-shelf natural-language-inference model as an ALTERNATIVE ATOMIC
SCORER to the paper's 4-axis LLM scorer. NLI outputs three probabilities
that sum to 1:

    P(entailment)   → m_C (mass on CONFIRMED)
    P(contradiction) → m_R (mass on REJECTED)
    P(neutral)      → m_Θ (mass on ignorance {C, R})

Because NLI's softmax already produces a proper Basic Belief Assignment,
we skip the paper's L2 transformation (m_C = ((max(E,0)/2)^2)·W) and
plug NLI outputs directly into the SAME downstream Yager combination
that the flat-DST pipeline uses. This turns the L2 vs alternative-norm
choice into an empirical question — L2 was designed for discrete
quantized inputs (E ∈ {−2..2}, W ∈ [0,1]); NLI produces calibrated
continuous probabilities where L2's squaring may or may not help.

What this compares:
    - 4-axis LLM → L2 BBA → Yager → verdict  (paper's Pure Flat DST)
    - NLI       → direct BBA → Yager → verdict  (this script)

Same downstream machinery, different atomic BBA. If NLI-DST > 4-axis-DST,
the L2 parameterization was suboptimal for the primary scorer's output
distribution. If comparable, the L2 choice was defensible. If worse,
the LLM's 4-axis annotation contains signal NLI doesn't recover.

Two decoders emitted:
    (a) Pure NLI-DST — arg-max over root (m_C, m_R, m_Θ) after Yager
    (b) NLI-DST-Hybrid — falls back to Vanilla-LLM when Pure abstains

Output CSV matches kg_comparison_result_*.csv schema so downstream
analysis and bootstrap CI consume it directly.

Model default: MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
(strong general NLI, trained on MNLI + FEVER for fact-checking relevance).
Configurable via --nli-model.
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
csv.field_size_limit(sys.maxsize)

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


# --------------------------------------------------------------------------
# Data loaders (same conventions as graphrag/faiss baselines)
# --------------------------------------------------------------------------

def load_scored_triples(path: str) -> Dict[str, List[Dict]]:
    by_claim: Dict[str, List[Dict]] = defaultdict(list)
    if not os.path.exists(path):
        return dict(by_claim)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            cid = r.get("claim_id", "").strip()
            if cid:
                by_claim[cid].append(r)
    return dict(by_claim)


def load_gold_and_vanilla(gbf_csv: str) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if not os.path.exists(gbf_csv):
        return out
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


def triple_to_text(t: Dict) -> str:
    s = t.get("subject", "").replace("_", " ").strip()
    p = t.get("predicate", "").replace("_", " ").strip()
    o = t.get("object", "").replace("_", " ").strip()
    if s and p and o:
        return f"{s} {p} {o}."
    return ""


# --------------------------------------------------------------------------
# Yager combination on BBAs over frame Θ = {C, R}
# --------------------------------------------------------------------------

def yager_combine(m1: Tuple[float, float, float],
                  m2: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """
    Yager's rule over frame Θ = {C, R}.
    Focal elements: C (singleton), R (singleton), Θ (ignorance).
    Conflict mass K is absorbed into m(Θ).

        m(C)  = m1(C)m2(C) + m1(C)m2(Θ) + m1(Θ)m2(C)
        m(R)  = m1(R)m2(R) + m1(R)m2(Θ) + m1(Θ)m2(R)
        K     = m1(C)m2(R) + m1(R)m2(C)
        m(Θ)  = m1(Θ)m2(Θ) + K
    """
    c1, r1, t1 = m1
    c2, r2, t2 = m2
    c = c1*c2 + c1*t2 + t1*c2
    r = r1*r2 + r1*t2 + t1*r2
    K = c1*r2 + r1*c2
    t = t1*t2 + K
    return (c, r, t)


def yager_reduce(bbas: List[Tuple[float, float, float]]
                 ) -> Tuple[float, float, float]:
    if not bbas:
        return (0.0, 0.0, 1.0)  # total ignorance
    result = bbas[0]
    for m in bbas[1:]:
        result = yager_combine(result, m)
    return result


def decode_verdict(m: Tuple[float, float, float],
                   nei_gamma: float = 1.0) -> str:
    """
    Arg-max decoding with abstention. m(Θ) is scaled by nei_gamma before
    comparison (γ=1.0 = standard argmax; higher γ = more abstention).
    """
    m_C, m_R, m_theta = m
    v_C = m_C
    v_R = m_R
    v_theta = nei_gamma * m_theta
    if v_theta >= v_C and v_theta >= v_R:
        return NEI
    if v_C >= v_R:
        return "CONFIRMED"
    return "REJECTED"


# --------------------------------------------------------------------------
# NLI scorer
# --------------------------------------------------------------------------

class NLIScorer:
    """Wraps a transformers pipeline for NLI. Softmax outputs 3 probs.

    Model label conventions vary — this class auto-detects entailment /
    neutral / contradiction indices from label strings at load time.
    """
    def __init__(self, model_name: str, device: Optional[str] = None,
                 batch_size: int = 16):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        self.model_name = model_name
        self.batch_size = batch_size
        print(f"[nli] loading {model_name}", file=sys.stderr)
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        # Device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        self.device = device
        self.model.to(device)
        print(f"  loaded in {time.time()-t0:.1f}s (device={device})", file=sys.stderr)

        # Auto-detect label indices from config
        id2label = self.model.config.id2label  # {0: "entailment", ...}
        label_map: Dict[str, int] = {}
        for idx, name in id2label.items():
            low = name.lower()
            if "entail" in low:      label_map["entailment"] = int(idx)
            elif "neutral" in low:   label_map["neutral"] = int(idx)
            elif "contradict" in low: label_map["contradiction"] = int(idx)
        assert set(label_map.keys()) == {"entailment", "neutral", "contradiction"}, \
            f"NLI model labels not detected: id2label={id2label}"
        self.idx_ent = label_map["entailment"]
        self.idx_neu = label_map["neutral"]
        self.idx_con = label_map["contradiction"]

    def score_batch(self, premise_hypothesis_pairs: List[Tuple[str, str]]
                    ) -> List[Tuple[float, float, float]]:
        """Return list of (P_entailment, P_contradiction, P_neutral) per pair."""
        if not premise_hypothesis_pairs:
            return []
        import torch
        with torch.no_grad():
            enc = self.tokenizer(
                [p for p, h in premise_hypothesis_pairs],
                [h for p, h in premise_hypothesis_pairs],
                padding=True, truncation=True, max_length=256, return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        out = []
        for p in probs:
            out.append((float(p[self.idx_ent]),
                        float(p[self.idx_con]),
                        float(p[self.idx_neu])))
        return out

    def score_pairs(self, pairs: List[Tuple[str, str]]
                    ) -> List[Tuple[float, float, float]]:
        results: List[Tuple[float, float, float]] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i+self.batch_size]
            results.extend(self.score_batch(batch))
        return results


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="NLI-based DST atomic scorer + Yager fusion (Pure + Hybrid decoders)."
    )
    parser.add_argument("--scored-triples", type=str, required=True,
                        help="Path to scored_triples_<mode>_4axis.csv (used only for triple text per claim; NLI re-scores).")
    parser.add_argument("--gbf-csv", type=str, required=True,
                        help="Path to primary DST CSV (claim + human_verdict + without_kg_verdict).")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["docs", "gold", "answer", "pubhealth"])
    parser.add_argument("--output-dir", type=str, required=True)
    # NLI
    parser.add_argument("--nli-model", type=str,
                        default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
                        help="HuggingFace NLI model (default: DeBERTa-v3-large trained on MNLI+FEVER).")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device: cuda/mps/cpu. Auto-detects if omitted.")
    parser.add_argument("--batch-size", type=int, default=16)
    # DST
    parser.add_argument("--nei-gamma", type=float, default=1.0,
                        help="Abstention threshold on m(Θ). Default 1.0 = standard argmax.")
    parser.add_argument("--max-triples-per-claim", type=int, default=30)
    # Runtime
    parser.add_argument("--limit", "--max-claims", dest="limit", type=int, default=0,
                        help="Process only first N claims (0 = all).")
    parser.add_argument("--cache-file", type=str, default=None,
                        help="Cache NLI scores per (claim_id, triple_text) so re-runs skip inference.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-samples", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load inputs
    print(f"[nli-dst mode={args.mode}] loading data", file=sys.stderr)
    triples_by_claim = load_scored_triples(args.scored_triples)
    gbf_data = load_gold_and_vanilla(args.gbf_csv)
    print(f"  loaded triples for {len(triples_by_claim)} claims; {len(gbf_data)} rows in gbf",
          file=sys.stderr)

    # NLI cache
    cache: Dict[str, Tuple[float, float, float]] = {}
    cache_file = args.cache_file or os.path.join(args.output_dir, f"nli_cache_{args.mode}.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                raw = json.load(f)
                cache = {k: tuple(v) for k, v in raw.items()}
            print(f"  loaded {len(cache)} cached NLI scores", file=sys.stderr)
        except Exception as e:
            print(f"  cache load failed: {e}", file=sys.stderr)

    # Init NLI (only if not dry-run)
    scorer = None if args.dry_run else NLIScorer(
        args.nli_model, device=args.device, batch_size=args.batch_size)

    ordered_cids = list(gbf_data.keys())
    if args.limit > 0:
        ordered_cids = ordered_cids[: args.limit]

    debug_left = args.debug_samples
    t0 = time.time()
    out_rows: List[Dict[str, str]] = []
    for i, cid in enumerate(ordered_cids):
        row = gbf_data[cid]
        claim = row["claim"] or "(no claim text)"
        triples = triples_by_claim.get(cid, [])[: args.max_triples_per_claim]

        # Prepare NLI (premise=triple text, hypothesis=claim)
        triple_texts = [triple_to_text(t) for t in triples]
        triple_texts = [tt for tt in triple_texts if tt]

        # Cache-lookup vs NLI-call split
        need_scoring: List[str] = []
        need_scoring_keys: List[str] = []
        cached_bbas: List[Tuple[float, float, float]] = []
        for tt in triple_texts:
            key = f"{cid}||{tt}"
            if key in cache:
                cached_bbas.append(cache[key])
            else:
                need_scoring.append(tt)
                need_scoring_keys.append(key)

        # NLI-score the uncached
        if need_scoring and not args.dry_run:
            pairs = [(tt, claim) for tt in need_scoring]
            new_bbas = scorer.score_pairs(pairs)
            for k, bba in zip(need_scoring_keys, new_bbas):
                cache[k] = bba
            cached_bbas.extend(new_bbas)
        elif args.dry_run:
            # Ignorance BBA for dry-run
            cached_bbas.extend([(0.0, 0.0, 1.0) for _ in need_scoring])

        # Combine via Yager
        m_root = yager_reduce(cached_bbas) if cached_bbas else (0.0, 0.0, 1.0)
        pure_verdict = decode_verdict(m_root, nei_gamma=args.nei_gamma)

        # Hybrid: fall back to Vanilla-LLM on abstain
        vllm = row.get("without_kg_verdict", NEI)
        hybrid_verdict = vllm if pure_verdict == NEI else pure_verdict

        if debug_left > 0:
            print(f"[nli-dst] cid={cid}  n_triples={len(triple_texts)}  "
                  f"m=({m_root[0]:.3f},{m_root[1]:.3f},{m_root[2]:.3f})  "
                  f"pure={pure_verdict}  hybrid={hybrid_verdict}",
                  file=sys.stderr)
            debug_left -= 1

        out_rows.append({
            "claim_id": cid,
            "human_verdict": row["human_verdict"],
            "answer_verdict": row.get("answer_verdict", ""),
            "without_kg_verdict": row["without_kg_verdict"],
            "pure_nli_dst_verdict": pure_verdict,
            "hybrid_nli_dst_verdict": hybrid_verdict,
            "m_C": f"{m_root[0]:.4f}",
            "m_R": f"{m_root[1]:.4f}",
            "m_theta": f"{m_root[2]:.4f}",
            "n_triples_scored": len(cached_bbas),
        })

        # Save cache periodically
        if (i + 1) % 25 == 0:
            with open(cache_file, "w") as f:
                json.dump({k: list(v) for k, v in cache.items()}, f)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(ordered_cids)}  elapsed={time.time()-t0:.1f}s  "
                  f"cache_size={len(cache)}", file=sys.stderr)

    # Final cache save
    with open(cache_file, "w") as f:
        json.dump({k: list(v) for k, v in cache.items()}, f)

    # Write TWO CSVs — one for Pure, one for Hybrid — so downstream analysis
    # treats them as separate systems (same as run_hgbf_dst.py convention).
    ts = time.strftime("%Y%m%d_%H%M%S")

    pure_csv = os.path.join(args.output_dir,
        f"kg_comparison_result_{args.mode}_nli_dst_{ts}.csv")
    hybrid_csv = os.path.join(args.output_dir,
        f"kg_comparison_result_{args.mode}_nli_dst_hybrid_{ts}.csv")

    fieldnames = ["claim_id", "with_kg_verdict", "human_verdict", "answer_verdict",
                  "with_kg_vs_human_is_correct", "without_kg_verdict",
                  "m_C", "m_R", "m_theta", "n_triples_scored"]

    for out_path, verdict_key in [(pure_csv, "pure_nli_dst_verdict"),
                                    (hybrid_csv, "hybrid_nli_dst_verdict")]:
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in out_rows:
                row_out = {
                    "claim_id": r["claim_id"],
                    "with_kg_verdict": r[verdict_key],
                    "human_verdict": r["human_verdict"],
                    "answer_verdict": r["answer_verdict"],
                    "with_kg_vs_human_is_correct":
                        str(r[verdict_key] == r["human_verdict"]),
                    "without_kg_verdict": r["without_kg_verdict"],
                    "m_C": r["m_C"], "m_R": r["m_R"], "m_theta": r["m_theta"],
                    "n_triples_scored": r["n_triples_scored"],
                }
                w.writerow(row_out)
        print(f"[nli-dst mode={args.mode}] wrote {out_path}", file=sys.stderr)

    _quick_report(out_rows, args.mode, args.output_dir, ts, args)


def _quick_report(rows, mode: str, output_dir: str, ts: str, args):
    CLASSES = ("CONFIRMED", "REJECTED", NEI)

    def score(pairs):
        n = len(pairs); corr = sum(1 for p, g in pairs if p == g); macf1 = 0.0; per = {}
        for cls in CLASSES:
            tp = sum(1 for p, g in pairs if p == cls and g == cls)
            fp = sum(1 for p, g in pairs if p == cls and g != cls)
            fn = sum(1 for p, g in pairs if p != cls and g == cls)
            pr = tp/(tp+fp) if (tp+fp) else 0.0
            rc = tp/(tp+fn) if (tp+fn) else 0.0
            f1 = 2*pr*rc/(pr+rc) if (pr+rc) else 0.0
            macf1 += f1; per[cls] = f1
        return {"n": n, "acc": 100*corr/n if n else 0.0, "macF1": 100*macf1/3, "per": per}

    pure_pairs = [(r["pure_nli_dst_verdict"], r["human_verdict"]) for r in rows if r["human_verdict"]]
    hyb_pairs  = [(r["hybrid_nli_dst_verdict"], r["human_verdict"]) for r in rows if r["human_verdict"]]

    m_pure = score(pure_pairs)
    m_hyb  = score(hyb_pairs)

    txt_path = os.path.join(output_dir, f"nli_dst_metrics_{mode}_{ts}.txt")
    with open(txt_path, "w") as f:
        f.write(f"NLI-DST metrics — mode={mode}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"NLI model: {args.nli_model}\n")
        f.write(f"nei_gamma: {args.nei_gamma}   max_triples_per_claim: {args.max_triples_per_claim}\n\n")
        for tag, m in [("Pure NLI-DST", m_pure), ("Hybrid NLI-DST", m_hyb)]:
            f.write(f"--- {tag} ---\n")
            f.write(f"  n = {m['n']}\n")
            f.write(f"  accuracy: {m['acc']:.2f}%\n")
            f.write(f"  macro-F1: {m['macF1']:.2f}%\n")
            for cls in CLASSES:
                short = {"CONFIRMED": "CONF", "REJECTED": "REJ", NEI: "NEI"}[cls]
                f.write(f"    {short:5s} F1 = {100*m['per'][cls]:.2f}%\n")
            f.write("\n")

    print(f"[nli-dst] wrote metrics: {txt_path}", file=sys.stderr)
    print(f"  Pure   acc={m_pure['acc']:.2f}%  macF1={m_pure['macF1']:.2f}%",
          file=sys.stderr)
    print(f"  Hybrid acc={m_hyb['acc']:.2f}%  macF1={m_hyb['macF1']:.2f}%",
          file=sys.stderr)


if __name__ == "__main__":
    main()
