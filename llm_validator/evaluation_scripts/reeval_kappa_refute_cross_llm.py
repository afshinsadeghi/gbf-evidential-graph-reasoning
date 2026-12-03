#!/usr/bin/env python3
"""
Full-DAG κ_refute swap across all four benchmarks × all three LLMs
(GPT-4.1, Gemma-27B, Llama-3.3-70B).

Formula
-------
    κ_refute(c) = min(1, |{t ∈ G_ctx(c) : E(t) < 0}| / n_ref,c)
    n_ref,c    = dev-set 95th percentile of per-claim refuting-triple count
                 within the same LLM's scored_triples.

For each (LLM, benchmark), performs:
  (1) LLM-κ reproduction pass — no intervention on absence_topical_mass;
      cross-checks the Hybrid mF1 against the deployed CSV.
  (2) κ_refute swap pass — substitutes absence_topical_mass on every
      negation_by_absence compound with κ_refute for that claim.
  (3) Vanilla-LLM read-off from the same run's `without_kg_verdict`.

Reports Pure/Hybrid Acc & mF1 side-by-side and the Δ vs LLM-κ.
Writes to results/results_kappa_statistical/cross_llm/<llm>/<mode>/.

Usage
-----
    python reeval_kappa_refute_cross_llm.py \\
        --output evaluation_scripts/reeval_kappa_refute_cross_llm_report.txt
"""

from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import random
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "src/pipeline/m3_fact_check/graphical_GBF-DST"))
import hgbf_dst as _hgbf  # noqa: E402
from run_hgbf_dst import build_dag, load_scored, load_gbf  # noqa: E402
from group_identifier import cache_key  # noqa: E402

csv.field_size_limit(10 ** 7)

CONF = "CONFIRMED"; REJ = "REJECTED"
NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


def norm(v: str) -> str:
    v = (v or "").strip().upper()
    if "CONFIRMED" in v and "REJECTED" not in v: return "CONF"
    if "REJECTED"  in v and "CONFIRMED" not in v: return "REJ"
    if any(k in v for k in ("INSUFFICIENT", "CONFLICTING", "NEI",
                            "NOT ENOUGH", "MIXTURE", "UNPROVEN")):
        return "NEI"
    return v[:6]


def macro_f1(pairs, classes=("CONF", "REJ", "NEI")):
    f1s = []
    for c in classes:
        tp = sum(1 for p, h in pairs if p == c and h == c)
        fp = sum(1 for p, h in pairs if p == c and h != c)
        fn = sum(1 for p, h in pairs if p != c and h == c)
        prec = tp / (tp + fp) if tp + fp else 0
        rec  = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)
    return sum(f1s) / len(f1s)


def acc_and_mf1(pairs):
    if not pairs: return 0.0, 0.0
    acc = 100 * sum(1 for p, g in pairs if p == g) / len(pairs)
    mf1 = 100 * macro_f1(pairs)
    return acc, mf1


def _newest(pat):
    m = sorted(glob.glob(pat))
    return m[-1] if m else None


# LLM-specific path resolution.
def resolve(llm: str, mode: str, results_root: str) -> Optional[dict]:
    """Return per-LLM per-benchmark paths. None if not available."""
    dst = os.path.join(results_root, "graphical_GBF-DST")
    if llm == "gpt4.1":
        base = f"{dst}/deployed_topk_tau060_freshcache"
        cfg = {
            "gold":      (f"{base}/gold/K1_disc_on",       1, "gold"),
            "answer":    (f"{base}/answer/K0_disc_on",     0, "answer"),
            "docs":      (f"{base}/docs/K4_disc_on",       4, "docs"),
            "pubhealth": (f"{base}/pubhealth/K0_disc_on",  0, "docs"),
        }[mode]
        subdir, root_topk, hyb_name = cfg
        tri_root = os.path.join(results_root, "scores_averitec_thr060")
        triples = {
            "gold":      f"{tri_root}/gold/scored_triples_gold_4axis.csv",
            "answer":    f"{tri_root}/answer/scored_triples_answer_4axis.csv",
            "docs":      f"{tri_root}/docs/scored_triples_docs_4axis.csv",
            "pubhealth": f"{tri_root}/pubhealth/scored_triples_pubhealth_4axis.csv",
        }[mode]
        cache = _newest(f"{subdir}/group_id_cache_*.json")
        hyb   = _newest(f"{subdir}/kg_comparison_result_{hyb_name}_hgbf_dst_hybrid_*.csv")
    elif llm in ("gemma", "lamma"):
        subdir = f"{dst}/{llm}_{mode}_thr060_4axis"
        root_topk = {"gold": 1, "answer": 0, "docs": 4, "pubhealth": 0}[mode]
        tri_root = os.path.join(results_root, f"scores_averitec_thr060_{llm}")
        triples = f"{tri_root}/{mode}/scored_triples_{mode}_4axis.csv"
        cache = _newest(f"{subdir}/group_id_cache_*.json")
        # Filename varies — try both patterns
        hyb = _newest(f"{subdir}/kg_comparison_result_{mode}_hgbf_dst_hybrid_*.csv")
        if not hyb:
            hyb = _newest(f"{subdir}/kg_comparison_result_*_hgbf_dst_hybrid_*.csv")
    else:
        raise ValueError(llm)

    if not (triples and os.path.exists(triples) and cache and hyb):
        return None
    return dict(triples=triples, cache=cache, hyb=hyb, root_topk=root_topk)


def compute_kappa_refute(scored: Dict[str, list], seed: int = 42) -> Dict[str, float]:
    """κ_refute per claim = min(1, n(E<0) / n_ref)."""
    n_neg: Dict[str, int] = defaultdict(int)
    for cid, tri_list in scored.items():
        for t in tri_list:
            try: e = float(t.get("score", 0) or 0)
            except Exception: e = 0.0
            if e < 0: n_neg[cid] += 1
    all_cids = sorted(scored.keys())
    rng = random.Random(seed)
    idx = list(range(len(all_cids))); rng.shuffle(idx)
    cut = len(idx) // 2
    dev = [all_cids[i] for i in idx[:cut]]
    vals = sorted(n_neg.get(c, 0) for c in dev)
    n_ref = max(float(vals[int(0.95 * (len(vals) - 1))]) if vals else 1.0, 1.0)
    return {cid: min(1.0, n_neg.get(cid, 0) / n_ref) for cid in all_cids}, n_ref


def evaluate_llm_mode(llm: str, mode: str, results_root: str,
                      W_write) -> Optional[dict]:
    paths = resolve(llm, mode, results_root)
    if paths is None:
        W_write(f"  [{llm}/{mode}] paths missing, skipping"); return None

    scored = load_scored(paths["triples"])
    gbf    = load_gbf(paths["hyb"])
    with open(paths["cache"]) as f:
        cache = json.load(f)
    kappa_by_cid, n_ref = compute_kappa_refute(scored)
    gbf_by_cid = {r["claim_id"]: r for r in gbf}

    def evaluate_variant(variant: str) -> Tuple[Dict[str, str], Dict[str, str]]:
        preds_pure: Dict[str, str] = {}
        preds_hyb:  Dict[str, str] = {}
        for r in gbf:
            cid = r["claim_id"]
            gold = r.get("human_verdict", "")
            if not gold or gold == "ERROR": continue
            tri = scored.get(cid, [])
            if not tri:
                preds_pure[cid] = NEI
                preds_hyb[cid]  = r.get("without_kg_verdict", "") or NEI
                continue
            key = cache_key(cid, tri)
            gir = cache.get(key, {"compounds": [], "orphan_triple_ids": []})
            if variant == "refute":
                new_comps = []
                for c in gir.get("compounds", []):
                    if isinstance(c, dict) and c.get("type") == "negation_by_absence":
                        cc = dict(c)
                        cc["absence_topical_mass"] = kappa_by_cid.get(cid, 0.0)
                        new_comps.append(cc)
                    else:
                        new_comps.append(c)
                gir = dict(gir); gir["compounds"] = new_comps
            dag = build_dag(cid, "", tri, gir)
            verdict, _ = dag.evaluate(nei_gamma=1.0, root_topk=paths["root_topk"])
            preds_pure[cid] = verdict
            preds_hyb[cid] = r.get("without_kg_verdict", "") or NEI \
                if verdict == NEI else verdict
        return preds_pure, preds_hyb

    def pairs_of(preds):
        out = []
        for cid, v in preds.items():
            g = gbf_by_cid.get(cid, {}).get("human_verdict", "")
            if norm(g) in ("CONF", "REJ", "NEI"):
                out.append((norm(v), norm(g)))
        return out

    llm_pure, llm_hyb = evaluate_variant("llm")
    ref_pure, ref_hyb = evaluate_variant("refute")

    llm_p, llm_h = pairs_of(llm_pure), pairs_of(llm_hyb)
    ref_p, ref_h = pairs_of(ref_pure), pairs_of(ref_hyb)

    # Vanilla-LLM from without_kg_verdict on the same claims
    van = []
    for r in gbf:
        g = norm(r.get("human_verdict", ""))
        p = norm(r.get("without_kg_verdict", ""))
        if g in ("CONF", "REJ", "NEI"): van.append((p, g))

    # Deployed Hybrid from with_kg_verdict (cache-provenance check)
    dep = []
    for r in gbf:
        g = norm(r.get("human_verdict", ""))
        p = norm(r.get("with_kg_verdict", ""))
        if g in ("CONF", "REJ", "NEI"): dep.append((p, g))

    row = {
        "llm": llm, "mode": mode, "n": len(llm_h), "n_ref_refute": n_ref,
        "van_acc": acc_and_mf1(van)[0], "van_mf1": acc_and_mf1(van)[1],
        "dep_acc": acc_and_mf1(dep)[0], "dep_mf1": acc_and_mf1(dep)[1],
        "llm_pure_acc": acc_and_mf1(llm_p)[0], "llm_pure_mf1": acc_and_mf1(llm_p)[1],
        "llm_hyb_acc":  acc_and_mf1(llm_h)[0], "llm_hyb_mf1":  acc_and_mf1(llm_h)[1],
        "ref_pure_acc": acc_and_mf1(ref_p)[0], "ref_pure_mf1": acc_and_mf1(ref_p)[1],
        "ref_hyb_acc":  acc_and_mf1(ref_h)[0], "ref_hyb_mf1":  acc_and_mf1(ref_h)[1],
    }
    row["prov_delta"] = row["llm_hyb_mf1"] - row["dep_mf1"]
    row["hyb_delta"]  = row["ref_hyb_mf1"] - row["llm_hyb_mf1"]
    row["pure_delta"] = row["ref_pure_mf1"] - row["llm_pure_mf1"]
    W_write(f"  [{llm}/{mode}]  n={row['n']}  n_ref={n_ref:.0f}  "
            f"LLM-hyb={row['llm_hyb_mf1']:.2f}  κ_refute-hyb={row['ref_hyb_mf1']:.2f}  "
            f"Δ={row['hyb_delta']:+.2f}  van={row['van_mf1']:.2f}  "
            f"prov_check_Δ={row['prov_delta']:+.2f}")
    return row


def analyze(results_root: str, output: Optional[str] = None) -> None:
    lines: List[str] = []
    def W(s=""):
        lines.append(s); print(s, flush=True)

    W("=" * 116)
    W("κ_refute FULL-DAG SWAP — cross-LLM, cross-benchmark")
    W("=" * 116)
    W("Formula: κ_refute(c) = min(1, n(E<0) / n_ref) with n_ref = dev p95 of "
      "per-claim refuting-triple count.")
    W("")

    rows = []
    for llm in ("gpt4.1", "gemma", "lamma"):
        W(f"\n### LLM = {llm} ###")
        for mode in ("gold", "answer", "docs", "pubhealth"):
            r = evaluate_llm_mode(llm, mode, results_root, W)
            if r: rows.append(r)

    # summary table
    W("")
    W("=" * 116)
    W("SUMMARY TABLE  (Hybrid Acc/mF1: LLM-κ → κ_refute)")
    W("=" * 116)
    W(f"  {'LLM':<8}  {'Mode':<10}  {'n':>5}  "
      f"{'Vanilla mF1':>11}  {'LLM-κ Hyb mF1':>14}  "
      f"{'κ_refute Hyb mF1':>17}  {'Δ vs LLM-κ':>11}")
    for r in rows:
        W(f"  {r['llm']:<8}  {r['mode']:<10}  {r['n']:>5}  "
          f"{r['van_mf1']:>11.2f}  {r['llm_hyb_mf1']:>14.2f}  "
          f"{r['ref_hyb_mf1']:>17.2f}  {r['hyb_delta']:>+11.2f}")
    W("")
    W("Δ >= 0 means κ_refute matches or beats the LLM emission in Hybrid mF1 on this cell.")

    if output:
        open(output, "w").write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results-root", default="results")
    p.add_argument("--output", default=None)
    a = p.parse_args()
    analyze(a.results_root, a.output)


if __name__ == "__main__":
    main()
