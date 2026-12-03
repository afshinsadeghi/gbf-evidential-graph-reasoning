#!/usr/bin/env python3
"""
cluster_dedup_refusion.py
-------------------------
Post-hoc DST refusion that replaces Shafer's greedy pairwise discounting
with agglomerative CLUSTERING of polar triples and selection of one
representative per cluster.

Motivation:
Yager's rule accumulates conflict mass K multiplicatively across triples
with any nonzero polarity. On high-recall retrievals (40-80 triples per
claim) with many `SUPPORTS_but_indirectly` and `REFUTES_but_indirectly`
scores, this drives K toward 1.0 and forces NEI even when the net
evidence polarity is decisive. Shafer's greedy discounting reduces
individual masses but does NOT reduce the triple COUNT feeding the fusion.

The cluster-and-representative approach reduces the triple count
directly: near-duplicates in the semantic space collapse to one per
cluster, restoring the independence assumption Yager's rule relies on.

Pipeline per claim:
  1. Load scored triples (E, W, subject, predicate, object).
  2. Split into polar (E != 0) and neutral (E == 0). Neutrals don't
     contribute to fusion (m_C = m_R = 0), so cluster them or drop
     them — we drop them here to keep the fusion sharp.
  3. Cluster polar triples using cosine similarity of TF-IDF character
     n-grams on the subject+predicate+object text. Threshold τ_sim=0.72
     matches the value the current Shafer discount uses.
  4. From each cluster, keep the triple with the highest |E|*W (largest
     single-triple mass contribution). Everything else in the cluster
     is dropped.
  5. Fuse the representatives under L2 (energy) BBA + Yager's rule.
     No Shafer discounting — clustering already handles redundancy.
  6. Verdict by argmax over {m_C, m_R, m_theta}.

Output CSV follows kg_comparison_result_*.csv schema and plugs into
bootstrap_ci.py without further changes.

Usage:
    python3 cluster_dedup_refusion.py \
        --scored-triples results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --gbf-csv        results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_<ts>.csv \
        --mode           docs \
        --output-dir     results/scores_averitec_baseline_cluster_dedup/docs \
        --tau-sim        0.72
"""
import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

# Zero external deps — union-find single-linkage clustering with
# character-trigram Jaccard similarity. Deterministic, no model downloads,
# no ML runtime. The clustering mechanism is orthogonal to the choice of
# similarity metric: swap this out for sentence-transformer embeddings +
# cosine or Qwen embeddings + cosine if you have those loaded already.

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


# ------------------------------------------------------------------
# BBA construction — L2 (energy) as recommended by the paper's norm ablation
# ------------------------------------------------------------------
def bba_l2(E: float, W: float) -> Tuple[float, float, float]:
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0,  min(1.0, float(W)))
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
    if v_C >= v_R and v_C >= v_NEI:
        return "CONFIRMED"
    if v_R >= v_C and v_R >= v_NEI:
        return "REJECTED"
    return NEI


# ------------------------------------------------------------------
# Clustering + representative selection
# ------------------------------------------------------------------
def _char_trigrams(s: str, n: int = 3) -> set:
    """Character n-grams for Jaccard similarity. Lower-cased, word-boundary
    aware (pad with a space so word-initial/final trigrams are captured)."""
    s = " " + (s or "").lower().replace("_", " ") + " "
    if len(s) < n:
        return {s}
    return {s[i:i+n] for i in range(len(s) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cluster_polar_triples(polar_triples: List[Dict], tau_sim: float) -> List[int]:
    """
    Union-find single-linkage clustering with character-trigram Jaccard
    similarity on the triple text. Two triples with Jaccard >= tau_sim
    end up in the same cluster.

    Union-find + single-linkage is O(n^2) per claim in the worst case
    but n is bounded by max_triples (100 in these experiments) so the
    total runtime is trivial. The resulting clusters are transitive:
    if A ~ B and B ~ C, then all three end up in one cluster even if
    A and C aren't directly similar. This matches Shafer's per-triple
    discount step's chain semantics.
    """
    n = len(polar_triples)
    if n <= 1:
        return [0] * n
    # Character-trigram fingerprints for each triple text
    grams = [
        _char_trigrams(
            f"{t.get('subject','')} {t.get('predicate','')} {t.get('object','')}"
        )
        for t in polar_triples
    ]
    # Union-find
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
            if _jaccard(grams[i], grams[j]) >= tau_sim:
                union(i, j)
    # Assign compact cluster labels
    roots: Dict[int, int] = {}
    labels: List[int] = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels.append(roots[r])
    return labels


def select_representatives(polar_triples: List[Dict], labels: List[int]) -> List[Dict]:
    """
    From each cluster, keep the triple whose |E|*W is largest — this is
    the "single-triple mass contribution" ordering the pipeline already
    uses (verify_claim_dst sorts by W descending for the discount step).
    Ties broken by lowest input index for determinism.
    """
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i, lbl in enumerate(labels):
        clusters[lbl].append(i)
    reps = []
    for lbl, member_idxs in clusters.items():
        best = max(
            member_idxs,
            key=lambda i: (abs(polar_triples[i]["E"]) * polar_triples[i]["W"], -i),
        )
        reps.append(polar_triples[best])
    return reps


# ------------------------------------------------------------------
# CSV loaders / correctness rewriting
# ------------------------------------------------------------------
def load_scored_by_claim(scored_csv: str) -> Dict[str, List[Dict]]:
    per_claim: Dict[str, List[Dict]] = defaultdict(list)
    with open(scored_csv) as f:
        for row in csv.DictReader(f):
            try:
                E = float(row.get("score", 0.0))
                W = float(row.get("strength", 0.5))
            except (TypeError, ValueError):
                continue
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


def recompute_correctness(row: Dict[str, str], verdict: str,
                          n_before: int, n_after: int, fused: Dict[str, float]) -> Dict[str, str]:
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
        f"[cluster-dedup] n_polar_before={n_before} n_polar_after={n_after}  "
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
        description="Post-hoc DST refusion with cluster-then-representative "
                    "redundancy handling instead of Shafer greedy discounting."
    )
    parser.add_argument("--scored-triples", type=str, required=True)
    parser.add_argument("--gbf-csv",        type=str, required=True,
                        help="Row template — schema-compatible kg_comparison_result_*.csv")
    parser.add_argument("--mode",           type=str, required=True,
                        choices=["docs", "gold", "answer"])
    parser.add_argument("--output-dir",     type=str, required=True)
    parser.add_argument("--tau-sim",        type=float, default=0.72,
                        help="Cosine similarity threshold for clustering; matches the "
                             "SIM_THRESHOLD used by the pipeline's current Shafer discount.")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    scored = load_scored_by_claim(args.scored_triples)
    gbf_rows = load_gbf_rows(args.gbf_csv)

    stats = {"total_polar_before": 0, "total_polar_after": 0, "n_claims_with_polar": 0}
    out_rows = []
    for r in gbf_rows:
        r = dict(r)
        triples = scored.get(r.get("claim_id", ""), [])
        polar = [t for t in triples if t["E"] != 0]
        if not polar:
            # Nothing to fuse — mimic empty-triples behaviour: NEI, ignorance=1.
            fused = {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0, "K": 0.0}
            r = recompute_correctness(r, NEI, 0, 0, fused)
            out_rows.append(r); continue

        stats["n_claims_with_polar"] += 1
        stats["total_polar_before"] += len(polar)
        labels = cluster_polar_triples(polar, tau_sim=args.tau_sim)
        reps = select_representatives(polar, labels)
        stats["total_polar_after"] += len(reps)

        bbas = [bba_l2(t["E"], t["W"]) for t in reps]
        fused = yager_fuse(bbas)
        verdict = decide(fused)
        r = recompute_correctness(r, verdict, len(polar), len(reps), fused)
        out_rows.append(r)

    out_path = os.path.join(
        args.output_dir,
        f"kg_comparison_result_{args.mode}_l2yager_cluster_dedup_{ts}.csv",
    )
    write_csv_like(out_rows, gbf_rows[0], out_path)

    # Summary — how much did clustering compress?
    n = stats["n_claims_with_polar"]
    if n:
        avg_before = stats["total_polar_before"] / n
        avg_after  = stats["total_polar_after"]  / n
        ratio      = avg_before / max(avg_after, 1e-9)
        print(f"\n[mode={args.mode}] cluster-dedup summary:")
        print(f"  claims with polar triples: {n}")
        print(f"  avg polar triples per claim BEFORE clustering: {avg_before:.1f}")
        print(f"  avg polar triples per claim AFTER  clustering: {avg_after:.1f}   (compression {ratio:.2f}x)")
    print(f"  wrote {out_path}")

    # Distribution of emitted verdicts
    from collections import Counter
    c = Counter(r["with_kg_verdict"] for r in out_rows)
    print(f'  verdict distribution: CONF={c.get("CONFIRMED",0)}  '
          f'REJ={c.get("REJECTED",0)}  NEI={c.get(NEI,0)}')


if __name__ == "__main__":
    main()
