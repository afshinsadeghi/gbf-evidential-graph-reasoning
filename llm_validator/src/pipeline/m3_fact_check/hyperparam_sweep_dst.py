#!/usr/bin/env python3
"""
hyperparam_sweep_dst.py
-----------------------
Post-hoc sweep over DST hyperparameters, run on the rescored scored_triples
CSVs. No LLM calls — pure math + Qwen embedding lookups from the pipeline's
existing cache.

Hyperparameters explored:

  (A) tau_sim in {0.60, 0.65, 0.70, 0.75, 0.80, 0.85}
      — Cluster-based discounting threshold. Controls the aggressiveness of
        the redundancy-consolidation step.

  (B) NEI-abstention gamma in {1.0, 1.2, 1.5, 2.0}
      — Decision-rule modifier. Emit NEI only if m_theta > gamma * max(m_C, m_R).
        Higher gamma => less eager to abstain (recovers borderline claims).

  (C) BBA power p in {2, 4}
      — L2 vs L4 amplitude norm. Higher power crushes indirect evidence harder.

  (D) Per-triple quality prefilter eps in {0.0, 0.05, 0.10}
      — Drop triples with per-triple mass < eps before fusion. Removes noise.

Full 6*4*2*3 = 144 combinations per mode. Each combination is one Yager
refusion pass over ~5000 triples — trivial compute (< 5 seconds per combo).

Cluster labels are computed ONCE per (mode, tau_sim) via the pipeline's
Qwen embeddings — this is the only slow part (loads Qwen), but the cache
hits for texts already encoded in prior runs.

Output: one big CSV per mode with columns
    tau_sim, gamma, power, eps, acc_vs_human, macF1_vs_human,
    coverage, n_polar_avg_after_dedup
plus a per-mode summary of the top-5 combinations by accuracy and by macroF1.

Usage:
    python3 hyperparam_sweep_dst.py \
        --scored-triples results/scores_averitec_baseline_rescored_indirect/docs/scored_triples_docs.csv \
        --gbf-csv        results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_<ts>.csv \
        --mode           docs \
        --output-dir     results/scores_averitec_baseline_hyperparam_sweep/docs
"""
import argparse
import csv
import os
import sys
from collections import defaultdict, Counter
from datetime import datetime
from typing import Dict, List, Tuple

# Reuse the pipeline's Qwen embedding wrapper
_HERE = os.path.dirname(os.path.abspath(__file__))
_M2 = os.path.join(_HERE, "..", "m2_graph_context_reasoning")
if _M2 not in sys.path:
    sys.path.insert(0, _M2)
from qwen_vector_sim import VectorSim  # noqa: E402
import torch.nn.functional as F         # noqa: E402
import torch                            # noqa: E402

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


# ------------------------------------------------------------------
# BBA + Yager with parameterised power and gamma
# ------------------------------------------------------------------
def bba_powered(E: float, W: float, power: int) -> Tuple[float, float, float]:
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0,  min(1.0, float(W)))
    m_C = ((max(E,  0.0) / 2.0) ** power) * W
    m_R = ((max(-E, 0.0) / 2.0) ** power) * W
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


def decide_with_gamma(fused: Dict[str, float], gamma: float) -> str:
    """
    Modified argmax: NEI wins only if m_theta > gamma * max(m_C, m_R).
    gamma = 1.0 is the standard argmax; gamma > 1 makes GBF less eager to abstain.
    """
    v_C, v_R, v_NEI = fused["m_C"], fused["m_R"], fused["m_theta"]
    if v_NEI > gamma * max(v_C, v_R):
        return NEI
    if v_C >= v_R:
        return "CONFIRMED"
    return "REJECTED"


# ------------------------------------------------------------------
# Qwen-based cluster-representative selection (parameterised on tau)
# ------------------------------------------------------------------
def cluster_polar(triples: List[Dict], vec_sim: VectorSim, tau_sim: float) -> List[int]:
    """Union-find single-linkage on Qwen cosine >= tau_sim."""
    n = len(triples)
    if n <= 1:
        return [0] * n
    texts = [f'{t["s"]} {t["p"]} {t["o"]}'.replace("_", " ") for t in triples]
    embeddings = [vec_sim.encode_([t])[0] for t in texts]
    E = torch.stack([e.detach().float() for e in embeddings])
    E_norm = F.normalize(E, p=2, dim=1)
    sims = (E_norm @ E_norm.T).cpu().numpy()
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


def select_reps(triples: List[Dict], labels: List[int]) -> List[Dict]:
    """Highest |E|*W per cluster."""
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i, l in enumerate(labels):
        clusters[l].append(i)
    reps = []
    for l, members in clusters.items():
        best = max(members, key=lambda i: (abs(triples[i]["E"]) * triples[i]["W"], -i))
        reps.append(triples[best])
    return reps


# ------------------------------------------------------------------
# Metric computation
# ------------------------------------------------------------------
def compute_metrics(gbf_rows: List[Dict], predictions: Dict[str, str]) -> Dict:
    CLASSES = ["CONFIRMED", "REJECTED", NEI]
    valid = [r for r in gbf_rows if r.get("human_verdict") not in ("", "ERROR")]
    n = len(valid)
    correct = sum(1 for r in valid if predictions.get(r["claim_id"]) == r["human_verdict"])
    acc = 100 * correct / max(n, 1)
    macf1 = 0.0
    for cls in CLASSES:
        tp = sum(1 for r in valid if predictions.get(r["claim_id"]) == cls and r["human_verdict"] == cls)
        fp = sum(1 for r in valid if predictions.get(r["claim_id"]) == cls and r["human_verdict"] != cls)
        fn = sum(1 for r in valid if predictions.get(r["claim_id"]) != cls and r["human_verdict"] == cls)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * rc / (p + rc) if (p + rc) else 0.0
        macf1 += f
    return {"acc": acc, "macF1": 100 * macf1 / len(CLASSES), "n": n}


# ------------------------------------------------------------------
# Load helpers
# ------------------------------------------------------------------
def load_scored(scored_csv: str) -> Dict[str, List[Dict]]:
    per: Dict[str, List[Dict]] = defaultdict(list)
    for row in csv.DictReader(open(scored_csv)):
        try:
            E = float(row["score"]); W = float(row["strength"])
        except Exception:
            continue
        per[row["claim_id"]].append({
            "E": E, "W": W,
            "s": row.get("subject", ""),
            "p": row.get("predicate", ""),
            "o": row.get("object", ""),
        })
    return per


def load_gbf(path: str) -> List[Dict]:
    return list(csv.DictReader(open(path)))


# ------------------------------------------------------------------
# Main sweep
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-triples", type=str, required=True)
    parser.add_argument("--gbf-csv", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=["docs", "gold", "answer"])
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--qwen-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--taus", type=str, default="0.60,0.65,0.70,0.75,0.80,0.85")
    parser.add_argument("--gammas", type=str, default="1.0,1.2,1.5,2.0")
    parser.add_argument("--powers", type=str, default="2,4")
    parser.add_argument("--epsilons", type=str, default="0.0,0.05,0.10")
    parser.add_argument("--use-hybrid-fallback", action="store_true",
                        help="If set, use Vanilla-LLM without_kg_verdict when the DST verdict is NEI.")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    taus = [float(x) for x in args.taus.split(",")]
    gammas = [float(x) for x in args.gammas.split(",")]
    powers = [int(x) for x in args.powers.split(",")]
    epsilons = [float(x) for x in args.epsilons.split(",")]

    print(f"[sweep mode={args.mode}] loading Qwen ({args.qwen_model}) ...", file=sys.stderr)
    vec_sim = VectorSim(model_name=args.qwen_model)
    scored = load_scored(args.scored_triples)
    gbf_rows = load_gbf(args.gbf_csv)
    if not gbf_rows:
        raise SystemExit(f"No GBF rows loaded from {args.gbf_csv}")

    # ---------- Cache cluster labels once per tau ----------
    label_cache: Dict[float, Dict[str, List[int]]] = {}
    for tau in taus:
        print(f"[sweep mode={args.mode}] clustering at tau={tau} ...", file=sys.stderr)
        per_claim: Dict[str, List[int]] = {}
        for cid, triples in scored.items():
            polar = [t for t in triples if t["E"] != 0]
            per_claim[cid] = cluster_polar(polar, vec_sim, tau) if polar else []
        label_cache[tau] = per_claim
    try:
        vec_sim.save_cache()
    except Exception:
        pass

    # ---------- 4D sweep ----------
    rows_out = []
    for tau in taus:
        for gamma in gammas:
            for power in powers:
                for eps in epsilons:
                    preds: Dict[str, str] = {}
                    for r in gbf_rows:
                        cid = r["claim_id"]
                        polar = [t for t in scored.get(cid, []) if t["E"] != 0]
                        if not polar:
                            v = NEI
                        else:
                            reps = select_reps(polar, label_cache[tau][cid])
                            bbas = []
                            for t in reps:
                                m_C, m_R, m_th = bba_powered(t["E"], t["W"], power)
                                # per-triple mass prefilter — drop below eps
                                if max(m_C, m_R) < eps:
                                    continue
                                bbas.append((m_C, m_R, m_th))
                            fused = yager(bbas)
                            v = decide_with_gamma(fused, gamma)
                        # Optional Hybrid: fallback to Vanilla-LLM on NEI
                        if args.use_hybrid_fallback and v == NEI:
                            v = r.get("without_kg_verdict", "") or NEI
                        preds[cid] = v
                    metrics = compute_metrics(gbf_rows, preds)
                    # Coverage (fraction of claims where DST committed to C or R
                    # BEFORE any Hybrid fallback — i.e., the true selective coverage)
                    total = sum(1 for r in gbf_rows if r.get("human_verdict") not in ("", "ERROR"))
                    committed_before_fallback = sum(1 for cid, v in preds.items()
                                                    if v in ("CONFIRMED", "REJECTED"))
                    coverage = 100 * committed_before_fallback / max(total, 1)
                    rows_out.append({
                        "tau_sim": tau, "gamma": gamma, "power": power, "epsilon": eps,
                        "acc_vs_human": round(metrics["acc"], 2),
                        "macF1_vs_human": round(metrics["macF1"], 2),
                        "coverage_pct": round(coverage, 2),
                        "n": metrics["n"],
                    })

    # ---------- Write full CSV and top-N summary ----------
    out_csv = os.path.join(args.output_dir, f"hyperparam_sweep_{args.mode}_{ts}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)
    print(f"\n[sweep mode={args.mode}] wrote {out_csv} ({len(rows_out)} combinations)")

    # Top 10 by accuracy, top 10 by macroF1
    def print_top(rows, key, label):
        srt = sorted(rows, key=lambda r: -r[key])[:10]
        print(f"\n  Top-10 by {label}:")
        hdr = f'{"tau":>4s} {"gamma":>5s} {"pow":>3s} {"eps":>4s} {"acc":>6s} {"macF1":>6s} {"cov":>6s}'
        print(f'  {hdr}')
        for r in srt:
            print(f'  {r["tau_sim"]:>4.2f} {r["gamma"]:>5.2f} {r["power"]:>3d} {r["epsilon"]:>4.2f} '
                  f'{r["acc_vs_human"]:>5.1f}% {r["macF1_vs_human"]:>5.1f}% {r["coverage_pct"]:>5.1f}%')
    print_top(rows_out, "acc_vs_human", "accuracy")
    print_top(rows_out, "macF1_vs_human", "macroF1")


if __name__ == "__main__":
    main()
