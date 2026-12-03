#!/usr/bin/env python3
"""
summation_vs_yager_ablation.py

Ablation for reviewer Xn3n W5: summation baseline vs Yager fusion at the root.

Deployed (Yager): root BBAs are fused with Yager's rule, verdict = argmax over
m(C), m(R), m(Theta); NEI defers to the Vanilla-LLM verdict (Hybrid).

Summation baseline: the same root BBAs (same hierarchy, compounds, kappa_refute,
per-benchmark root top-k) are aggregated as a signed sum
    S = sum_i ( m_i(C) - m_i(R) )
and the verdict is CONF if S > theta, REJ if S < -theta, NEI otherwise (NEI
defers to Vanilla, as in the deployed Hybrid). Summation has no ignorance
channel, so it needs the NEI threshold theta. We report
  * theta = 0      (pure sign; NEI only when S == 0, e.g. no polar evidence)
  * theta = dev    (theta maximising Hybrid macro-F1 on the seed-42 dev half,
                    the same split used for n_ref in kappa_refute)
Metrics are on all claims (the dev half included, which if anything favours
the tuned baseline). Paired bootstrap Yager - Sum (2000 resamples, seed 42).

Offline: cached scored triples + group-identifier cache, no LLM calls, no
pipeline code modified (hgbf_dst.yager is swapped only inside this script).

Usage:
    python evaluation_scripts/summation_vs_yager_ablation.py \
        --llm gpt4.1 --modes gold answer docs pubhealth
Output: evaluation_scripts/summation_vs_yager_ablation_<llm>_<YYYYMMDD_HHMMSS>.md
"""
from __future__ import annotations
import argparse, csv, json, os, random, sys
from datetime import datetime
csv.field_size_limit(10 ** 7)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src/pipeline/m3_fact_check/graphical_GBF-DST"))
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

YAGER = hgbf_dst.yager
CANON = dict(zip(("CONF", "REJ", "NEI"), VERDICT_CLASSES))


def _sum_rule(bbas):
    """Stand-in for yager(): carries the signed sum S in the fused dict."""
    S = sum(c - r for c, r, _ in bbas) if bbas else 0.0
    return {"m_C": max(S, 0.0), "m_R": max(-S, 0.0), "m_theta": 0.0, "_S": S}


def per_claim(rows, scored, cache, kappa, root_topk):
    """Return {cid: (yager_pure_verdict, S, vanilla_verdict)}."""
    out = {}
    for r in rows:
        cid = r["claim_id"]
        tri = scored.get(cid, [])
        vfb = r.get("without_kg_verdict", "") or NEI
        if not tri:
            out[cid] = (NEI, 0.0, vfb)
            continue
        gir = cache.get(cache_key(cid, tri), {"compounds": [], "orphan_triple_ids": []})
        comps = []
        for c in gir.get("compounds", []):
            if isinstance(c, dict) and c.get("type") == "negation_by_absence":
                c = dict(c); c["absence_topical_mass"] = kappa.get(cid, 0.0)
            comps.append(c)
        gir = dict(gir); gir["compounds"] = comps
        y_verdict, _ = build_dag(cid, "", tri, gir).evaluate(nei_gamma=1.0, root_topk=root_topk)
        hgbf_dst.yager = _sum_rule
        try:
            _, fused = build_dag(cid, "", tri, gir).evaluate(nei_gamma=1.0, root_topk=root_topk)
        finally:
            hgbf_dst.yager = YAGER
        out[cid] = (y_verdict, fused.get("_S", 0.0), vfb)
    return out


def sum_verdict(S, theta):
    if S > theta: return "CONFIRMED"
    if S < -theta: return "REJECTED"
    return NEI


def hybrid(pure, vfb):
    return vfb if pure == NEI else pure


def one_mode(llm, mode, n_res, seed):
    paths = resolve(llm, mode, "results")
    if paths is None:
        return None
    scored = load_scored(paths["triples"])
    rows = [r for r in csv.DictReader(open(paths["hyb"]))
            if norm(r.get("human_verdict", "")) in ("CONF", "REJ", "NEI")]
    with open(paths["cache"]) as f:
        cache = json.load(f)
    kappa, _ = compute_kappa_refute(scored, seed=seed)
    gold = {r["claim_id"]: norm(r["human_verdict"]) for r in rows}
    pc = per_claim(rows, scored, cache, kappa, paths["root_topk"])
    cids = list(gold)

    # dev half: same seed-42 split as compute_kappa_refute
    all_cids = sorted(scored.keys())
    idx = list(range(len(all_cids))); random.Random(seed).shuffle(idx)
    dev = {all_cids[i] for i in idx[: len(idx) // 2]}
    dev_cids = [c for c in cids if c in dev]

    absS = sorted(abs(pc[c][1]) for c in cids if pc[c][1] != 0.0)
    grid = sorted({0.0} | {round(absS[int(q / 100 * (len(absS) - 1))], 6)
                           for q in range(5, 100, 5)} if absS else {0.0})

    def hyb_preds(theta, subset):
        return [norm(hybrid(sum_verdict(pc[c][1], theta), pc[c][2])) for c in subset]

    def mf1(theta, subset):
        return acc_and_mf1(list(zip(hyb_preds(theta, subset), [gold[c] for c in subset])))[1]

    theta_dev = max(grid, key=lambda t: (mf1(t, dev_cids), -t))

    refs = [gold[c] for c in cids]
    y_h = [norm(hybrid(pc[c][0], pc[c][2])) for c in cids]
    res = {"Yager": dict(zip(("acc", "mf1"), acc_and_mf1(list(zip(y_h, refs)))), preds=y_h)}
    for name, th in (("Sum0", 0.0), ("SumDev", theta_dev)):
        p = hyb_preds(th, cids)
        res[name] = dict(zip(("acc", "mf1"), acc_and_mf1(list(zip(p, refs)))), preds=p,
                         nei=100 * sum(1 for c in cids if sum_verdict(pc[c][1], th) == NEI) / len(cids))
    res["Yager"]["nei"] = 100 * sum(1 for c in cids if pc[c][0] == NEI) / len(cids)
    bs = {}
    for name in ("Sum0", "SumDev"):
        bs[name] = paired_bootstrap_joint([CANON.get(x, x) for x in y_h],
                                          [CANON.get(x, x) for x in res[name]["preds"]],
                                          [CANON.get(x, x) for x in refs], n_resamples=n_res, seed=seed)
    return dict(n=len(cids), theta_dev=theta_dev, res=res, bs=bs)


def fmt_bs(b):
    s = lambda lo, hi: "sig" if lo > 0 or hi < 0 else "n.s."
    return (f"{b['acc_diff_pct']:+.2f} [{b['acc_lo_pct']:+.2f}, {b['acc_hi_pct']:+.2f}] {s(b['acc_lo_pct'], b['acc_hi_pct'])}",
            f"{b['mf1_diff_pct']:+.2f} [{b['mf1_lo_pct']:+.2f}, {b['mf1_hi_pct']:+.2f}] {s(b['mf1_lo_pct'], b['mf1_hi_pct'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="gpt4.1", choices=["gpt4.1", "gemma", "lamma"])
    ap.add_argument("--modes", nargs="+", default=["gold", "answer", "docs", "pubhealth"])
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    L = [f"# Summation vs Yager root fusion ({a.llm})", "",
         f"Generated {ts}. Script: `evaluation_scripts/summation_vs_yager_ablation.py`.", "",
         "Deployed Table-3 configuration; only the root aggregation changes. "
         "Sum: S = Σ(m_C − m_R), CONF if S>θ, REJ if S<−θ, else NEI→Vanilla. "
         "θ_dev maximises Hybrid macro-F1 on the seed-42 dev half. Offline, no LLM calls.", "",
         f"Run: `python evaluation_scripts/summation_vs_yager_ablation.py --llm {a.llm} --modes {' '.join(a.modes)}`", "",
         "| Mode | n | Yager Acc/mF1 (NEI%) | Sum θ=0 Acc/mF1 (NEI%) | θ_dev | Sum θ_dev Acc/mF1 (NEI%) |"
         " Yager−Sum0 ΔAcc | Yager−Sum0 ΔmF1 | Yager−SumDev ΔAcc | Yager−SumDev ΔmF1 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m in a.modes:
        r = one_mode(a.llm, m, a.n_resamples, a.seed)
        if r is None:
            L.append(f"| {m} | paths missing |" + " |" * 8); continue
        R = r["res"]
        cell = lambda k: f"{R[k]['acc']:.2f} / {R[k]['mf1']:.2f} ({R[k]['nei']:.1f})"
        b0, bd = fmt_bs(r["bs"]["Sum0"]), fmt_bs(r["bs"]["SumDev"])
        L.append(f"| {m} | {r['n']} | {cell('Yager')} | {cell('Sum0')} | {r['theta_dev']:.3f} | "
                 f"{cell('SumDev')} | {b0[0]} | {b0[1]} | {bd[0]} | {bd[1]} |")
        print(L[-1], flush=True)
    out = os.path.join(REPO, "evaluation_scripts", f"summation_vs_yager_ablation_{a.llm}_{ts}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
