#!/usr/bin/env python3
"""
cluster_aggregation_sweep.py
----------------------------
Post-hoc sweep over cluster AGGREGATION POLICIES. The Qwen-similarity
cluster-based discounting from the paper collapses a cluster of k
near-duplicate triples into a single BBA — but the choice of HOW to
aggregate the cluster's triples into that single BBA is a hyperparameter
we haven't explored yet.

Aggregation policies tested:

    representative  (baseline)   Pick one triple: argmax |E|*W. Everything
                                 else in the cluster contributes an identity
                                 factor to Yager's product (i.e., is dropped).

    sum_cap                      Sum per-triple L2 masses within cluster,
                                 cap at 1. Preserves cumulative evidence
                                 from the cluster without exceeding
                                 probability bounds.

    weighted_mean                E_agg = Σ(E_i·W_i) / Σ(W_i)   (weighted E)
                                 W_agg = mean(W_i)             (mean strength)
                                 Then L2 BBA on (E_agg, W_agg). Preserves the
                                 cluster's dominant polarity direction and
                                 average reliability.

    max_polarity                 E_agg = max_signed_by_|E|·W polarity,
                                 W_agg = max(W_i). Equivalent to rep for
                                 single-sign clusters; for mixed clusters,
                                 picks the strongest side.

    mini_yager                   Yager-fuse the k triples within the cluster
                                 using L2 BBAs, treating them as k
                                 independent sources; the fused mass IS the
                                 cluster's BBA. This is essentially "no
                                 dedup" applied only within-cluster.

Each policy is tested against the paper's best (tau=0.72, gamma=1.0, power=2,
epsilon=0.0) baseline. The comparison is with and without Vanilla-LLM
Hybrid fallback.

Output: one CSV per mode with all 5 policies × Hybrid on/off = 10 rows,
plus a summary table showing which policy wins by accuracy and by macroF1.

Usage:
    python3 cluster_aggregation_sweep.py \
        --scored-triples results/scores_averitec_baseline_rescored_indirect/docs/scored_triples_docs.csv \
        --gbf-csv        results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_<ts>.csv \
        --mode           docs \
        --output-dir     results/scores_averitec_baseline_cluster_aggregation_sweep/docs \
        --tau-sim        0.72
"""
import argparse
import csv
import os
import sys
from collections import defaultdict, Counter
from datetime import datetime
from typing import Dict, List, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_M2 = os.path.join(_HERE, "..", "m2_graph_context_reasoning")
if _M2 not in sys.path:
    sys.path.insert(0, _M2)
from qwen_vector_sim import VectorSim   # noqa: E402
import torch.nn.functional as F         # noqa: E402
import torch                            # noqa: E402

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


# ------------------------------------------------------------------
# L2 BBA + Yager (same as the paper's default)
# ------------------------------------------------------------------
def bba_l2(E: float, W: float) -> Tuple[float, float, float]:
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0,  min(1.0, float(W)))
    m_C = ((max(E,  0.0) / 2.0) ** 2) * W
    m_R = ((max(-E, 0.0) / 2.0) ** 2) * W
    return m_C, m_R, 1.0 - m_C - m_R


def yager(bbas: List[Tuple[float, float, float]]) -> Dict[str, float]:
    if not bbas:
        return {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0}
    s_C = s_R = s_th = 1.0
    for m_C, m_R, m_theta in bbas:
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
    K = 1.0 - s_C - s_R + s_th
    return {"m_C": s_C - s_th, "m_R": s_R - s_th, "m_theta": s_th + K}


def decide(fused: Dict[str, float]) -> str:
    v_C, v_R, v_NEI = fused["m_C"], fused["m_R"], fused["m_theta"]
    if v_C >= v_R and v_C >= v_NEI: return "CONFIRMED"
    if v_R >= v_C and v_R >= v_NEI: return "REJECTED"
    return NEI


# ------------------------------------------------------------------
# Qwen clustering (same as the paper's Qwen-CD)
# ------------------------------------------------------------------
def cluster_polar(triples: List[Dict], vec_sim: VectorSim, tau_sim: float) -> List[int]:
    n = len(triples)
    if n <= 1: return [0] * n
    texts = [f'{t["s"]} {t["p"]} {t["o"]}'.replace("_", " ") for t in triples]
    embs = [vec_sim.encode_([t])[0] for t in texts]
    E = torch.stack([e.detach().float() for e in embs])
    E_norm = F.normalize(E, p=2, dim=1)
    sims = (E_norm @ E_norm.T).cpu().numpy()
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry: parent[rx] = ry
    for i in range(n):
        for j in range(i + 1, n):
            if sims[i][j] >= tau_sim:
                union(i, j)
    roots: Dict[int, int] = {}
    labels: List[int] = []
    for i in range(n):
        r = find(i)
        if r not in roots: roots[r] = len(roots)
        labels.append(roots[r])
    return labels


# ------------------------------------------------------------------
# Aggregation policies — each returns a single BBA per cluster
# ------------------------------------------------------------------
def _cluster_indices(labels: List[int]) -> Dict[int, List[int]]:
    d: Dict[int, List[int]] = defaultdict(list)
    for i, l in enumerate(labels):
        d[l].append(i)
    return d


def aggregate_representative(triples: List[Dict], labels: List[int]) -> List[Tuple[float, float, float]]:
    """Baseline: pick argmax |E|*W per cluster; drop rest."""
    out = []
    for l, members in _cluster_indices(labels).items():
        best = max(members, key=lambda i: (abs(triples[i]["E"]) * triples[i]["W"], -i))
        out.append(bba_l2(triples[best]["E"], triples[best]["W"]))
    return out


def aggregate_sum_cap(triples: List[Dict], labels: List[int]) -> List[Tuple[float, float, float]]:
    """
    Sum per-triple L2 masses within cluster, cap at 1. Preserves cumulative
    evidence from the cluster without exceeding probability bounds.
    """
    out = []
    for l, members in _cluster_indices(labels).items():
        m_C = sum(bba_l2(triples[i]["E"], triples[i]["W"])[0] for i in members)
        m_R = sum(bba_l2(triples[i]["E"], triples[i]["W"])[1] for i in members)
        m_C = min(m_C, 1.0)
        m_R = min(m_R, 1.0)
        # If the two caps together exceed 1, scale down proportionally
        if m_C + m_R > 1.0:
            s = m_C + m_R
            m_C /= s; m_R /= s
        m_theta = 1.0 - m_C - m_R
        out.append((m_C, m_R, m_theta))
    return out


def aggregate_weighted_mean(triples: List[Dict], labels: List[int]) -> List[Tuple[float, float, float]]:
    """
    E_agg = weighted mean of E_i by W_i.
    W_agg = simple mean of W_i.
    Then L2 BBA on the aggregated (E_agg, W_agg).
    """
    out = []
    for l, members in _cluster_indices(labels).items():
        Es = [triples[i]["E"] for i in members]
        Ws = [triples[i]["W"] for i in members]
        w_sum = sum(Ws)
        E_agg = (sum(e * w for e, w in zip(Es, Ws)) / w_sum) if w_sum > 1e-9 else 0.0
        W_agg = w_sum / len(members)
        out.append(bba_l2(E_agg, W_agg))
    return out


def aggregate_max_polarity(triples: List[Dict], labels: List[int]) -> List[Tuple[float, float, float]]:
    """
    E_agg = signed E of the triple with max |E|*W within cluster,
    W_agg = max(W_i). For mixed-sign clusters, picks the strongest side.
    """
    out = []
    for l, members in _cluster_indices(labels).items():
        best = max(members, key=lambda i: abs(triples[i]["E"]) * triples[i]["W"])
        E_agg = triples[best]["E"]
        W_agg = max(triples[i]["W"] for i in members)
        out.append(bba_l2(E_agg, W_agg))
    return out


def aggregate_mini_yager(triples: List[Dict], labels: List[int]) -> List[Tuple[float, float, float]]:
    """
    Yager-fuse within cluster (treating in-cluster triples as k independent
    sources), producing one cluster BBA. Then the outer Yager will fuse
    across clusters. Extreme "no dedup" applied per-cluster.
    """
    out = []
    for l, members in _cluster_indices(labels).items():
        in_cluster_bbas = [bba_l2(triples[i]["E"], triples[i]["W"]) for i in members]
        fused = yager(in_cluster_bbas)
        out.append((fused["m_C"], fused["m_R"], fused["m_theta"]))
    return out


AGGREGATION_POLICIES = {
    "representative": aggregate_representative,
    "sum_cap":        aggregate_sum_cap,
    "weighted_mean":  aggregate_weighted_mean,
    "max_polarity":   aggregate_max_polarity,
    "mini_yager":     aggregate_mini_yager,
}


# ------------------------------------------------------------------
# I/O
# ------------------------------------------------------------------
def load_scored(scored_csv: str) -> Dict[str, List[Dict]]:
    per: Dict[str, List[Dict]] = defaultdict(list)
    for r in csv.DictReader(open(scored_csv)):
        try: E, W = float(r["score"]), float(r["strength"])
        except: continue
        per[r["claim_id"]].append({"E": E, "W": W, "s": r.get("subject",""), "p": r.get("predicate",""), "o": r.get("object","")})
    return per


def load_gbf(path: str) -> List[Dict]:
    return list(csv.DictReader(open(path)))


def compute_metrics(gbf_rows: List[Dict], preds: Dict[str, str]) -> Dict:
    CLASSES = ["CONFIRMED", "REJECTED", NEI]
    valid = [r for r in gbf_rows if r.get("human_verdict") not in ("", "ERROR")]
    n = len(valid)
    correct = sum(1 for r in valid if preds.get(r["claim_id"]) == r["human_verdict"])
    macf1 = 0.0
    for cls in CLASSES:
        tp = sum(1 for r in valid if preds.get(r["claim_id"]) == cls and r["human_verdict"] == cls)
        fp = sum(1 for r in valid if preds.get(r["claim_id"]) == cls and r["human_verdict"] != cls)
        fn = sum(1 for r in valid if preds.get(r["claim_id"]) != cls and r["human_verdict"] == cls)
        p = tp/(tp+fp) if (tp+fp) else 0
        rc = tp/(tp+fn) if (tp+fn) else 0
        f = 2*p*rc/(p+rc) if (p+rc) else 0
        macf1 += f
    return {"n": n, "acc": 100*correct/max(n,1), "macF1": 100*macf1/len(CLASSES)}


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-triples", type=str, required=True)
    parser.add_argument("--gbf-csv", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=["docs","gold","answer"])
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--tau-sim", type=float, default=0.72)
    parser.add_argument("--qwen-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[cluster-agg mode={args.mode}] loading Qwen ...", file=sys.stderr)
    vec_sim = VectorSim(model_name=args.qwen_model)
    scored = load_scored(args.scored_triples)
    gbf = load_gbf(args.gbf_csv)

    # Precompute cluster labels per claim
    labels_per_claim: Dict[str, List[int]] = {}
    for cid, triples in scored.items():
        polar = [t for t in triples if t["E"] != 0]
        labels_per_claim[cid] = cluster_polar(polar, vec_sim, args.tau_sim) if polar else []
    try: vec_sim.save_cache()
    except: pass

    # ---------- Run each aggregation policy × Hybrid on/off ----------
    rows_out = []
    for policy_name, agg_fn in AGGREGATION_POLICIES.items():
        for use_hybrid in [False, True]:
            preds: Dict[str, str] = {}
            for r in gbf:
                cid = r["claim_id"]
                polar = [t for t in scored.get(cid, []) if t["E"] != 0]
                if not polar:
                    v = NEI
                else:
                    bbas = agg_fn(polar, labels_per_claim[cid])
                    v = decide(yager(bbas))
                if use_hybrid and v == NEI:
                    v = r.get("without_kg_verdict", "") or NEI
                preds[cid] = v

            # Emit per-claim prediction CSV in the schema bootstrap_ci.py expects.
            # This makes any policy directly bootstrappable against any other.
            hyb_tag = "hybrid" if use_hybrid else "pure"
            pred_csv = os.path.join(
                args.output_dir,
                f"kg_comparison_result_{args.mode}_{policy_name}_{hyb_tag}_{ts}.csv"
            )
            with open(pred_csv, "w", newline="") as f:
                fld = ["claim_id", "with_kg_verdict", "human_verdict",
                       "answer_verdict", "with_kg_vs_human_is_correct",
                       "without_kg_verdict"]
                w = csv.DictWriter(f, fieldnames=fld)
                w.writeheader()
                for r in gbf:
                    cid = r["claim_id"]
                    hv = r.get("human_verdict", "")
                    pv = preds.get(cid, NEI)
                    w.writerow({
                        "claim_id": cid,
                        "with_kg_verdict": pv,
                        "human_verdict": hv,
                        "answer_verdict": r.get("answer_verdict", ""),
                        "with_kg_vs_human_is_correct": (pv == hv) if hv else "",
                        "without_kg_verdict": r.get("without_kg_verdict", ""),
                    })

            m = compute_metrics(gbf, preds)
            # Coverage BEFORE fallback (fraction of claims DST committed on)
            base_coverage = sum(1 for cid, tris in scored.items()
                                if [t for t in tris if t["E"] != 0]) if not use_hybrid else 0
            # (Recompute pre-fallback coverage properly by re-running without fallback)
            if use_hybrid:
                # Re-run the same policy without fallback and count coverage
                pre_committed = 0
                total_v = 0
                for r in gbf:
                    if r.get("human_verdict") in ("", "ERROR"): continue
                    total_v += 1
                    polar = [t for t in scored.get(r["claim_id"], []) if t["E"] != 0]
                    if not polar: continue
                    bbas = agg_fn(polar, labels_per_claim[r["claim_id"]])
                    v_dst = decide(yager(bbas))
                    if v_dst in ("CONFIRMED", "REJECTED"):
                        pre_committed += 1
                coverage_pre_fb = 100 * pre_committed / max(total_v, 1)
            else:
                committed = sum(1 for v in preds.values() if v in ("CONFIRMED", "REJECTED"))
                total_v = sum(1 for r in gbf if r.get("human_verdict") not in ("", "ERROR"))
                coverage_pre_fb = 100 * committed / max(total_v, 1)
            rows_out.append({
                "policy": policy_name,
                "hybrid_fallback": "yes" if use_hybrid else "no",
                "tau_sim": args.tau_sim,
                "n": m["n"],
                "acc_vs_human": round(m["acc"], 2),
                "macF1_vs_human": round(m["macF1"], 2),
                "coverage_dst_only": round(coverage_pre_fb, 2),
            })

    # Write CSV
    out_csv = os.path.join(args.output_dir, f"cluster_aggregation_sweep_{args.mode}_tau{args.tau_sim}_{ts}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)
    print(f"\n[cluster-agg mode={args.mode}] wrote {out_csv}")

    # Console summary
    print(f"\n=== MODE = {args.mode}  (tau_sim = {args.tau_sim}) ===")
    hdr = f'{"policy":15s} {"hybrid":>7s} {"acc":>7s} {"macF1":>7s} {"cov(DST)":>9s}'
    print(f'  {hdr}')
    for r in rows_out:
        print(f'  {r["policy"]:15s} {r["hybrid_fallback"]:>7s} {r["acc_vs_human"]:>6.1f}% {r["macF1_vs_human"]:>6.1f}% {r["coverage_dst_only"]:>7.1f}%')


if __name__ == "__main__":
    main()
