#!/usr/bin/env python3
"""
generate_kappa_refute_csvs.py

Persist the kappa_refute variant of the H-GBF Hybrid verdicts as CSVs
(same schema as the deployed CSVs) so the bootstrap CI script can be
pointed at them directly. This gives CI numbers that match the paper's
Table 3 (kappa_refute is the deployed coverage rule).

The verdicts themselves are produced by the SAME code path
reeval_kappa_refute_cross_llm.py already uses: build_dag + evaluate,
with the negation_by_absence absence_topical_mass replaced by
kappa_refute (dev-p95-normalised refuting-count).

Output CSVs live under evaluation_scripts/kappa_refute_csvs_YYYYMMDD/.
Point bootstrap_ci_hgbf_v2.py's --hgbf-csv at them.

Usage:
    python evaluation_scripts/generate_kappa_refute_csvs.py \\
        --llm gpt4.1 --modes gold answer docs pubhealth
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from datetime import datetime
csv.field_size_limit(10 ** 7)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src/pipeline/m3_fact_check/graphical_GBF-DST"))
sys.path.insert(0, os.path.join(REPO, "evaluation_scripts"))
os.chdir(REPO)

from run_hgbf_dst import build_dag, load_scored           # noqa: E402
from group_identifier import cache_key                    # noqa: E402
from reeval_kappa_refute_cross_llm import (               # noqa: E402
    resolve, compute_kappa_refute, NEI, norm,
)

def gen_one_cell(llm: str, mode: str, out_dir: str) -> None:
    paths = resolve(llm, mode, "results")
    if paths is None:
        print(f"  [{llm}/{mode}] paths missing, skipping")
        return
    scored = load_scored(paths["triples"])
    gbf = list(csv.DictReader(open(paths["hyb"])))
    with open(paths["cache"]) as f:
        cache = json.load(f)
    kappa, _ = compute_kappa_refute(scored)
    root_topk = paths["root_topk"]

    out_rows = []
    for r in gbf:
        cid = r["claim_id"]
        gv = r.get("human_verdict", "")
        tri = scored.get(cid, [])
        vfb = r.get("without_kg_verdict", "") or NEI
        if not tri:
            hyb_verdict = vfb
        else:
            key = cache_key(cid, tri)
            gir = cache.get(key, {"compounds": [], "orphan_triple_ids": []})
            new_comps = []
            for c in gir.get("compounds", []):
                if isinstance(c, dict) and c.get("type") == "negation_by_absence":
                    cc = dict(c)
                    cc["absence_topical_mass"] = kappa.get(cid, 0.0)
                    new_comps.append(cc)
                else:
                    new_comps.append(c)
            gir2 = dict(gir); gir2["compounds"] = new_comps
            dag = build_dag(cid, "", tri, gir2)
            verdict, _ = dag.evaluate(nei_gamma=1.0, root_topk=root_topk)
            hyb_verdict = vfb if verdict == NEI else verdict
        out_rows.append({
            "claim_id":                    cid,
            "with_kg_verdict":             hyb_verdict,
            "human_verdict":               gv,
            "answer_verdict":              r.get("answer_verdict", ""),
            "with_kg_vs_human_is_correct": "TRUE" if hyb_verdict == gv else "FALSE",
            "without_kg_verdict":          r.get("without_kg_verdict", ""),
        })

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(
        out_dir,
        f"kg_comparison_result_{mode}_hgbf_dst_hybrid_kappa_refute_{llm}.csv"
    )
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    # Quick accuracy check for sanity
    correct = sum(1 for r in out_rows if r["with_kg_vs_human_is_correct"] == "TRUE"
                  and r["human_verdict"])
    total = sum(1 for r in out_rows if r["human_verdict"])
    print(f"  [{llm}/{mode}] wrote n={len(out_rows)}  acc={100*correct/total:.2f}%")
    print(f"           -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--llm", type=str, default="gpt4.1",
                   choices=["gpt4.1", "gemma", "lamma"])
    p.add_argument("--modes", type=str, nargs="+",
                   default=["gold", "answer", "docs", "pubhealth"])
    p.add_argument("--out-dir", type=str,
                   default=f"evaluation_scripts/kappa_refute_csvs_"
                           f"{datetime.now().strftime('%Y%m%d')}")
    args = p.parse_args()
    for mode in args.modes:
        gen_one_cell(args.llm, mode, args.out_dir)


if __name__ == "__main__":
    main()
