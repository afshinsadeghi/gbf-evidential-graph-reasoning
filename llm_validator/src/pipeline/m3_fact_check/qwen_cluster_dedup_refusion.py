#!/usr/bin/env python3
"""
qwen_cluster_dedup_refusion.py
------------------------------
Semantic version of cluster_dedup_refusion.py — uses the SAME Qwen
embedding model as the pipeline's Shafer discount step, so clustering
respects semantic near-duplicates ("Trump won 2024 election" ≈ "Donald
Trump elected in 2024") that character-trigram Jaccard would miss.

Reuses:
  - The pipeline's cached (E_i, W_i) polarity/strength scores from
    scored_triples_<mode>.csv. No LLM calls; no re-scoring.
  - The pipeline's Qwen embedding cache (text_embeddings_cache.pt) so
    every triple the pipeline has already encoded is reused. First run
    on a new set of triples pays the encoding cost once; subsequent
    runs are near-instant.

Pipeline per claim:
  1. Load scored triples (E, W, subject, predicate, object).
  2. Filter to polar (E != 0) — neutrals contribute nothing under DST.
  3. Encode each polar triple's "subject predicate object" text with Qwen.
  4. Pairwise cosine similarity across all polar triples for the claim.
  5. Union-find single-linkage clustering at threshold τ_sim = 0.72
     (matching the pipeline's SIM_THRESHOLD used by Shafer discounting).
  6. Keep the triple with highest |E|*W per cluster.
  7. Fuse representatives under L2 (energy) BBA + Yager. No discounting.
  8. Verdict by argmax.

Output CSV follows kg_comparison_result_*.csv schema — plugs into
bootstrap_ci.py and sweep_retrieval_quality.py unchanged.

Usage:
    python3 qwen_cluster_dedup_refusion.py \
        --scored-triples results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --gbf-csv        results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_<ts>.csv \
        --mode           docs \
        --output-dir     results/scores_averitec_baseline_qwen_cluster_dedup/docs \
        --tau-sim        0.72 \
        --qwen-model     Qwen/Qwen3-Embedding-0.6B
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

# The pipeline's Qwen embedding wrapper lives under m2_graph_context_reasoning
# because it's shared with the retrieval side. Add that folder to sys.path so
# we can import VectorSim from a standalone script.
_HERE = os.path.dirname(os.path.abspath(__file__))
_M2_PATH = os.path.join(_HERE, "..", "m2_graph_context_reasoning")
if _M2_PATH not in sys.path:
    sys.path.insert(0, _M2_PATH)
from qwen_vector_sim import VectorSim   # noqa: E402  (sys.path edit above)

import torch.nn.functional as F           # noqa: E402
import torch                              # noqa: E402

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


# ------------------------------------------------------------------
# BBA (L2 energy) + Yager combination — same as l2_norm_refusion.py
# ------------------------------------------------------------------
def bba_l2(E: float, W: float) -> Tuple[float, float, float]:
    E = max(-2.0, min(2.0, float(E))); W = max(0.0, min(1.0, float(W)))
    m_C = ((max(E, 0.0) / 2.0) ** 2) * W
    m_R = ((max(-E, 0.0) / 2.0) ** 2) * W
    return m_C, m_R, 1.0 - m_C - m_R


def yager_fuse(bbas: List[Tuple[float, float, float]]) -> Dict[str, float]:
    if not bbas:
        return {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0, "K": 0.0}
    s_C = s_R = s_th = 1.0
    for m_C, m_R, m_theta in bbas:
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
    K = 1.0 - s_C - s_R + s_th
    return {"m_C": s_C - s_th, "m_R": s_R - s_th, "m_theta": s_th + K, "K": K}


def decide(fused: Dict[str, float]) -> str:
    v_C, v_R, v_NEI = fused["m_C"], fused["m_R"], fused["m_theta"]
    if v_C >= v_R and v_C >= v_NEI: return "CONFIRMED"
    if v_R >= v_C and v_R >= v_NEI: return "REJECTED"
    return NEI


# ------------------------------------------------------------------
# Qwen-based clustering
# ------------------------------------------------------------------
def _triple_text(t: Dict) -> str:
    """Same text form the pipeline's verify_claim_dst uses for discount similarity."""
    s = t.get("subject", "") or ""
    p = t.get("predicate", "") or ""
    o = t.get("object", "") or ""
    return f"{s} {p} {o}".replace("_", " ")


def batch_encode(vec_sim: VectorSim, texts: List[str]) -> List[torch.Tensor]:
    """
    Encode a batch of texts. VectorSim's encode_ handles caching per unique
    text — we call one-at-a-time here so cache hits work as designed
    (encode_ caches on tuple(texts)). For unseen texts the cost is one
    forward pass through Qwen per text.
    """
    out = []
    for t in texts:
        emb = vec_sim.encode_([t])   # returns list-like of tensor
        out.append(emb[0])
    return out


def cluster_by_qwen(polar_triples: List[Dict], vec_sim: VectorSim, tau_sim: float) -> List[int]:
    """
    Union-find single-linkage clustering on cosine similarity of Qwen embeddings
    of each polar triple's "subject predicate object" text. Threshold τ_sim=0.72
    matches the pipeline's SIM_THRESHOLD for Shafer discounting.
    """
    n = len(polar_triples)
    if n <= 1:
        return [0] * n
    texts = [_triple_text(t) for t in polar_triples]
    embeddings = batch_encode(vec_sim, texts)
    # Stack for vectorised pairwise cosine
    E = torch.stack([e.detach().float() for e in embeddings])          # (n, d)
    E_norm = F.normalize(E, p=2, dim=1)
    sims = (E_norm @ E_norm.T).cpu().numpy()                            # (n, n)

    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i in range(n):
        for j in range(i + 1, n):
            if sims[i][j] >= tau_sim:
                union(i, j)

    roots: Dict[int, int] = {}
    labels: List[int] = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels.append(roots[r])
    return labels


def select_representatives(polar_triples: List[Dict], labels: List[int]) -> List[Dict]:
    """One representative per cluster: highest |E|*W (largest single-triple mass)."""
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i, lbl in enumerate(labels):
        clusters[lbl].append(i)
    reps = []
    for lbl, members in clusters.items():
        best = max(members, key=lambda i: (abs(polar_triples[i]["E"]) * polar_triples[i]["W"], -i))
        reps.append(polar_triples[best])
    return reps


# ------------------------------------------------------------------
# CSV I/O
# ------------------------------------------------------------------
def load_scored_by_claim(scored_csv: str) -> Dict[str, List[Dict]]:
    per_claim: Dict[str, List[Dict]] = defaultdict(list)
    with open(scored_csv) as f:
        for row in csv.DictReader(f):
            try:
                E = float(row.get("score", 0.0)); W = float(row.get("strength", 0.5))
            except (TypeError, ValueError): continue
            per_claim[row["claim_id"]].append({
                "E": E, "W": W,
                "subject":   row.get("subject", ""),
                "predicate": row.get("predicate", ""),
                "object":    row.get("object", ""),
            })
    return per_claim


def load_gbf_rows(path: str) -> List[Dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def recompute_correctness(row: Dict[str, str], verdict: str, n_before: int, n_after: int,
                          fused: Dict[str, float]) -> Dict[str, str]:
    ans   = row.get("answer_verdict", "") or ""
    human = row.get("human_verdict", "") or ""
    row["with_kg_verdict"] = verdict
    row["with_kg_vs_answer_is_correct"] = (str(verdict == ans and ans != "").lower() if ans else "")
    row["with_kg_vs_human_is_correct"]  = (str(verdict == human and human != "").lower() if human else "")
    def _norm(s: str) -> str: return (s or "").strip().upper()
    row["with_kg_direct_match"] = (str(_norm(verdict) == _norm(ans)).lower() if ans else "")
    row["with_kg_llm_accuracy"] = ""
    row["with_kg_llm_agrees_with_direct"] = ""
    row["with_kg_explanation"] = (
        f"[qwen-cluster-dedup] n_polar_before={n_before} n_polar_after={n_after}  "
        f"m(C)={fused['m_C']:.4f}  m(R)={fused['m_R']:.4f}  "
        f"m(theta)={fused['m_theta']:.4f}  K={fused['K']:.4f}"
    )
    row["logical_explanation"] = ""
    row["kg_helps"] = ""; row["kg_helps_direct"] = ""
    return row


def write_csv_like(rows: List[Dict], template_row: Dict, path: str) -> None:
    fieldnames = list(template_row.keys())
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            for k in fieldnames:
                r.setdefault(k, "")
            w.writerow(r)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Cluster-dedup refusion using Qwen embeddings (same model as the "
                    "pipeline's Shafer discount). Reuses cached (E, W) scores and the "
                    "Qwen embeddings cache."
    )
    parser.add_argument("--scored-triples", type=str, required=True)
    parser.add_argument("--gbf-csv",        type=str, required=True,
                        help="Row template — schema-compatible kg_comparison_result_*.csv")
    parser.add_argument("--mode",           type=str, required=True,
                        choices=["docs", "gold", "answer"])
    parser.add_argument("--output-dir",     type=str, required=True)
    parser.add_argument("--tau-sim",        type=float, default=0.72,
                        help="Cosine similarity threshold; matches the pipeline's "
                             "SIM_THRESHOLD used by Shafer discounting.")
    parser.add_argument("--qwen-model",     type=str,
                        default="Qwen/Qwen3-Embedding-0.6B",
                        help="Qwen model name — pipeline default is Qwen3-Embedding-0.6B; "
                             "use Qwen3-Embedding-4B if you want the higher-fidelity "
                             "embedding the m2 retrieval side uses.")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[qwen-CD mode={args.mode}] loading Qwen model: {args.qwen_model} ...", file=sys.stderr)
    vec_sim = VectorSim(model_name=args.qwen_model)

    scored = load_scored_by_claim(args.scored_triples)
    gbf_rows = load_gbf_rows(args.gbf_csv)
    if not gbf_rows:
        raise SystemExit(f"No rows loaded from {args.gbf_csv}")

    stats = {"total_polar_before": 0, "total_polar_after": 0, "n_claims_with_polar": 0}
    out_rows = []
    for r in gbf_rows:
        r = dict(r)
        triples = scored.get(r.get("claim_id", ""), [])
        polar = [t for t in triples if t["E"] != 0]
        if not polar:
            fused = {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0, "K": 0.0}
            r = recompute_correctness(r, NEI, 0, 0, fused)
            out_rows.append(r); continue
        stats["n_claims_with_polar"] += 1
        stats["total_polar_before"] += len(polar)
        labels = cluster_by_qwen(polar, vec_sim, tau_sim=args.tau_sim)
        reps = select_representatives(polar, labels)
        stats["total_polar_after"] += len(reps)
        bbas = [bba_l2(t["E"], t["W"]) for t in reps]
        fused = yager_fuse(bbas)
        verdict = decide(fused)
        r = recompute_correctness(r, verdict, len(polar), len(reps), fused)
        out_rows.append(r)

    # Persist the embedding cache — any freshly encoded texts should
    # survive to the next run so we don't re-pay the encoding cost.
    try:
        vec_sim.save_cache()
    except Exception as e:
        print(f"[qwen-CD] warning: could not save embedding cache: {e}", file=sys.stderr)

    out_path = os.path.join(
        args.output_dir,
        f"kg_comparison_result_{args.mode}_l2yager_qwen_cluster_dedup_{ts}.csv",
    )
    write_csv_like(out_rows, gbf_rows[0], out_path)

    n = stats["n_claims_with_polar"]
    if n:
        avg_before = stats["total_polar_before"] / n
        avg_after  = stats["total_polar_after"]  / n
        ratio      = avg_before / max(avg_after, 1e-9)
        print(f"\n[mode={args.mode}] qwen-cluster-dedup summary:")
        print(f"  claims with polar triples: {n}")
        print(f"  avg polar triples per claim BEFORE clustering: {avg_before:.1f}")
        print(f"  avg polar triples per claim AFTER  clustering: {avg_after:.1f}   (compression {ratio:.2f}x)")
    print(f"  wrote {out_path}")

    from collections import Counter
    c = Counter(r["with_kg_verdict"] for r in out_rows)
    print(f'  verdict distribution: CONF={c.get("CONFIRMED",0)}  '
          f'REJ={c.get("REJECTED",0)}  NEI={c.get(NEI,0)}')


if __name__ == "__main__":
    main()
