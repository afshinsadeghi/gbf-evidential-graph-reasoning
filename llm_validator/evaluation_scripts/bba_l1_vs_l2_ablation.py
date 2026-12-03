#!/usr/bin/env python3
"""
bba_l1_vs_l2_ablation.py

Ablation for reviewer Xn3n W7: L1 vs L2 BBA construction.

  L2 (deployed):  m(C) = (max(E,0)/2)^2 * W,   m(R) = (max(-E,0)/2)^2 * W
  L1 (ablation):  m(C) = (max(E,0)/2)   * W,   m(R) = (max(-E,0)/2)   * W

Everything else is the deployed Table-3 configuration: same cached scored
triples, same group-identifier cache, kappa_refute coverage, per-benchmark
root top-k, argmax decoder, Hybrid deferral to the Vanilla-LLM verdict on NEI.
The L1 variant is obtained by temporarily replacing hgbf_dst.bba_l2 (used for
both leaf BBAs and the LLM compound BBA); no pipeline code is modified.
No LLM calls are made.

Reports per mode:
  * Hybrid accuracy / macro-F1 for L2 and L1 (L2 must reproduce Table 3)
  * standalone commit rate and committed accuracy (mechanism check)
  * paired bootstrap L2 - L1 (2000 resamples, seed 42, joint acc + mF1)

Usage (from repo root or anywhere):
    python evaluation_scripts/bba_l1_vs_l2_ablation.py \
        --llm gpt4.1 --modes gold answer docs pubhealth

Output: evaluation_scripts/bba_l1_vs_l2_ablation_<llm>_<YYYYMMDD_HHMMSS>.md
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from datetime import datetime
csv.field_size_limit(10 ** 7)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GBF_DIR = os.path.join(REPO, "src/pipeline/m3_fact_check/graphical_GBF-DST")
sys.path.insert(0, GBF_DIR)
sys.path.insert(0, os.path.join(REPO, "evaluation_scripts"))
os.chdir(REPO)

import hgbf_dst                                            # noqa: E402
from run_hgbf_dst import build_dag, load_scored            # noqa: E402
from group_identifier import cache_key                     # noqa: E402
from reeval_kappa_refute_cross_llm import (                # noqa: E402
    resolve, compute_kappa_refute, NEI, norm, acc_and_mf1,
)
from bootstrap_ci_hgbf_v2 import (                         # noqa: E402
    paired_bootstrap_joint, VERDICT_CLASSES,
)

BBA_L2 = hgbf_dst.bba_l2


def bba_l1(E: float, W: float):
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0, min(1.0, float(W)))
    m_C = (max(E, 0.0) / 2.0) * W
    m_R = (max(-E, 0.0) / 2.0) * W
    return m_C, m_R, 1.0 - m_C - m_R


def run_variant(bba_fn, rows, scored, cache, kappa, root_topk):
    """Return {cid: (pure_verdict, hybrid_verdict)} under the given BBA."""
    hgbf_dst.bba_l2 = bba_fn
    try:
        out = {}
        for r in rows:
            cid = r["claim_id"]
            tri = scored.get(cid, [])
            vfb = r.get("without_kg_verdict", "") or NEI
            if not tri:
                out[cid] = (NEI, vfb)
                continue
            gir = cache.get(cache_key(cid, tri),
                            {"compounds": [], "orphan_triple_ids": []})
            comps = []
            for c in gir.get("compounds", []):
                if isinstance(c, dict) and c.get("type") == "negation_by_absence":
                    c = dict(c)
                    c["absence_topical_mass"] = kappa.get(cid, 0.0)
                comps.append(c)
            gir = dict(gir)
            gir["compounds"] = comps
            dag = build_dag(cid, "", tri, gir)
            verdict, _ = dag.evaluate(nei_gamma=1.0, root_topk=root_topk)
            out[cid] = (verdict, vfb if verdict == NEI else verdict)
        return out
    finally:
        hgbf_dst.bba_l2 = BBA_L2


def one_mode(llm, mode, n_res, seed):
    paths = resolve(llm, mode, "results")
    if paths is None:
        return None
    scored = load_scored(paths["triples"])
    rows = [r for r in csv.DictReader(open(paths["hyb"]))
            if norm(r.get("human_verdict", "")) in ("CONF", "REJ", "NEI")]
    with open(paths["cache"]) as f:
        cache = json.load(f)
    kappa, _ = compute_kappa_refute(scored)
    gold = {r["claim_id"]: norm(r["human_verdict"]) for r in rows}

    res = {}
    for name, fn in (("L2", BBA_L2), ("L1", bba_l1)):
        v = run_variant(fn, rows, scored, cache, kappa, paths["root_topk"])
        hyb = [(norm(v[c][1]), gold[c]) for c in gold]
        pure = [(norm(v[c][0]), gold[c]) for c in gold]
        com = [p for p in pure if p[0] in ("CONF", "REJ")]
        acc, mf1 = acc_and_mf1(hyb)
        res[name] = dict(acc=acc, mf1=mf1,
                         commit=100 * len(com) / max(len(pure), 1),
                         com_acc=acc_and_mf1(com)[0],
                         preds=[p for p, _ in hyb])
    # bootstrap_ci_hgbf_v2 scores the canonical labels, not the short codes
    canon = dict(zip(("CONF", "REJ", "NEI"), VERDICT_CLASSES))
    refs = [canon[gold[c]] for c in gold]
    pa = [canon.get(p, p) for p in res["L2"]["preds"]]
    pb = [canon.get(p, p) for p in res["L1"]["preds"]]
    bs = paired_bootstrap_joint(pa, pb, refs, n_resamples=n_res, seed=seed)
    return dict(n=len(refs), root_topk=paths["root_topk"], res=res, bs=bs,
                src=paths["hyb"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="gpt4.1", choices=["gpt4.1", "gemma", "lamma"])
    ap.add_argument("--modes", nargs="+", default=["gold", "answer", "docs", "pubhealth"])
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    L = [f"# L1 vs L2 BBA ablation ({a.llm})", "",
         f"Generated {ts}. Script: `evaluation_scripts/bba_l1_vs_l2_ablation.py`.", "",
         "Deployed Table-3 configuration (kappa_refute, per-benchmark root top-k, "
         "Hybrid deferral); only the BBA amplitude changes. L1: m = (|E|/2)·W; "
         "L2 (deployed): m = (|E|/2)²·W. Offline, no LLM calls.", "",
         f"Run: `python evaluation_scripts/bba_l1_vs_l2_ablation.py --llm {a.llm} "
         f"--modes {' '.join(a.modes)}`", "",
         "| Mode | n | L2 Acc | L2 mF1 | L1 Acc | L1 mF1 | ΔAcc (L2−L1) [95% CI] | ΔmF1 (L2−L1) [95% CI] |"
         " L2 commit% / com.Acc | L1 commit% / com.Acc |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m in a.modes:
        r = one_mode(a.llm, m, a.n_resamples, a.seed)
        if r is None:
            L.append(f"| {m} | paths missing | | | | | | | | |"); continue
        x, y, b = r["res"]["L2"], r["res"]["L1"], r["bs"]
        sa = "sig" if b["acc_lo_pct"] > 0 or b["acc_hi_pct"] < 0 else "n.s."
        sm = "sig" if b["mf1_lo_pct"] > 0 or b["mf1_hi_pct"] < 0 else "n.s."
        L.append(f"| {m} | {r['n']} | {x['acc']:.2f} | {x['mf1']:.2f} | {y['acc']:.2f} | {y['mf1']:.2f} | "
                 f"{b['acc_diff_pct']:+.2f} [{b['acc_lo_pct']:+.2f}, {b['acc_hi_pct']:+.2f}] {sa} (p={b['acc_p_value']:.3f}) | "
                 f"{b['mf1_diff_pct']:+.2f} [{b['mf1_lo_pct']:+.2f}, {b['mf1_hi_pct']:+.2f}] {sm} (p={b['mf1_p_value']:.3f}) | "
                 f"{x['commit']:.1f} / {x['com_acc']:.2f} | {y['commit']:.1f} / {y['com_acc']:.2f} |")
        print(L[-1], flush=True)
    L += ["", "Sources: hybrid CSV per mode resolved by "
          "`reeval_kappa_refute_cross_llm.resolve`; scored triples and "
          "group-identifier cache from the same results folders."]
    out = os.path.join(REPO, "evaluation_scripts",
                       f"bba_l1_vs_l2_ablation_{a.llm}_{ts}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
