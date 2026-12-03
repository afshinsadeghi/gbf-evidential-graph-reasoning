#!/usr/bin/env python3
"""
refresh_all_cells_20260802.py

Refresh **all 12 (LLM, benchmark) deployed hybrid CSVs** by running the
current `hgbf_dst.py` DAG code path against the cached scored triples
and group-id caches. Writes new CSVs with a timestamped suffix so the
old CSVs are preserved for provenance.

For each cell, also computes:
- Pre-refresh Hybrid mF1 (from the existing deployed CSV)
- Post-refresh Hybrid mF1 (from the fresh live re-run)
- Verdict-flip count (rows where the deployed and refreshed verdicts differ)

Suffix: '_refreshed_{TIMESTAMP}' where TIMESTAMP=YYYYMMDD_HHMMSS.

Usage:
    python evaluation_scripts/refresh_all_cells_20260802.py \
        [--only gpt4.1/gold,gemma/answer] \
        [--dry-run]

Writes a summary report to:
    evaluation_scripts/refresh_all_cells_{TIMESTAMP}.txt
    evaluation_scripts/refresh_all_cells_{TIMESTAMP}.md
"""
from __future__ import annotations
import argparse, csv, glob, json, os, sys
from datetime import datetime
csv.field_size_limit(10 ** 7)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src/pipeline/m3_fact_check/graphical_GBF-DST"))
from run_hgbf_dst import build_dag, load_scored  # noqa: E402
from group_identifier import cache_key  # noqa: E402

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"

CELLS = [(llm, m) for llm in ("gpt4.1", "gemma", "lamma")
         for m in ("gold", "answer", "docs", "pubhealth")]


# ----------------------------- utilities -----------------------------

def _newest(pat: str):
    m = sorted(glob.glob(pat))
    return m[-1] if m else None


def _norm(v: str) -> str:
    v = (v or "").strip().upper()
    if "CONFIRMED" in v and "REJECTED" not in v: return "CONF"
    if "REJECTED" in v and "CONFIRMED" not in v: return "REJ"
    if any(k in v for k in ("INSUFFICIENT", "CONFLICTING", "NEI",
                            "NOT ENOUGH", "MIXTURE", "UNPROVEN")):
        return "NEI"
    return v[:6] or "UNK"


def _mf1(pairs, cls=("CONF", "REJ", "NEI")):
    n = len(pairs)
    acc = 100 * sum(1 for p, g in pairs if p == g) / n if n else 0.0
    f1s = []
    for c in cls:
        tp = sum(1 for p, g in pairs if p == c and g == c)
        fp = sum(1 for p, g in pairs if p == c and g != c)
        fn = sum(1 for p, g in pairs if p != c and g == c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return acc, 100 * sum(f1s) / len(f1s), n


def resolve(llm: str, mode: str, results_root: str = "results"):
    """Return dict with keys: triples, cache, hyb, root_topk, subdir, hyb_name."""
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
    elif llm in ("gemma", "lamma"):
        subdir = f"{dst}/{llm}_{mode}_thr060_4axis"
        root_topk = {"gold": 1, "answer": 0, "docs": 4, "pubhealth": 0}[mode]
        tri_root = os.path.join(results_root, f"scores_averitec_thr060_{llm}")
        triples = f"{tri_root}/{mode}/scored_triples_{mode}_4axis.csv"
        # File naming: pubhealth cell used mode="docs" internally (legacy)
        hyb_name = "docs" if mode == "pubhealth" else mode
    else:
        raise ValueError(llm)

    cache = _newest(f"{subdir}/group_id_cache_*.json")
    hyb = _newest(f"{subdir}/kg_comparison_result_{hyb_name}_hgbf_dst_hybrid_*.csv")
    if llm in ("gemma", "lamma") and not hyb:
        # Fallback: wildcard on mode
        hyb = _newest(f"{subdir}/kg_comparison_result_*_hgbf_dst_hybrid_*.csv")
    return dict(subdir=subdir, triples=triples, cache=cache,
                hyb=hyb, root_topk=root_topk, hyb_name=hyb_name)


# ----------------------------- refresh -----------------------------

def refresh_cell(llm: str, mode: str, ts: str, dry_run: bool = False):
    """Refresh one (LLM, mode) cell. Returns dict of pre/post/flip metrics."""
    p = resolve(llm, mode)
    for k in ("triples", "cache", "hyb"):
        if not p[k] or not os.path.exists(p[k]):
            print(f"  [{llm}/{mode}] MISSING {k}: {p[k]}")
            return None

    print(f"\n=== {llm.upper()} / {mode.upper()} ===")
    print(f"  subdir:  {p['subdir']}")
    print(f"  triples: {p['triples']}")
    print(f"  cache:   {p['cache']}")
    print(f"  hyb IN:  {p['hyb']}")

    scored = load_scored(p["triples"])
    gbf_rows = list(csv.DictReader(open(p["hyb"])))
    with open(p["cache"]) as f:
        cache = json.load(f)

    preds_pure, preds_hyb, masses = {}, {}, {}
    for r in gbf_rows:
        cid = r["claim_id"]
        gold = r.get("human_verdict", "")
        if not gold or gold == "ERROR":
            continue
        tri = scored.get(cid, [])
        if not tri:
            preds_pure[cid] = NEI
            preds_hyb[cid] = r.get("without_kg_verdict", "") or NEI
            masses[cid] = {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0,
                           "n_compounds": 0, "n_orphan_leaves": 0}
            continue
        key = cache_key(cid, tri)
        gir = cache.get(key, {"compounds": [], "orphan_triple_ids": []})
        dag = build_dag(cid, "", tri, gir)
        verdict, mass = dag.evaluate(nei_gamma=1.0, root_topk=p["root_topk"])
        preds_pure[cid] = verdict
        preds_hyb[cid] = r.get("without_kg_verdict", "") or NEI \
            if verdict == NEI else verdict
        masses[cid] = {"m_C": mass["m_C"], "m_R": mass["m_R"],
                       "m_theta": mass["m_theta"],
                       "n_compounds": len(dag.compounds),
                       "n_orphan_leaves": sum(
                           1 for leaf in dag.leaves
                           if leaf.id not in {c_leaf for c in dag.compounds
                                              for c_leaf in c.children})}

    # Pre-refresh mF1 (deployed CSV, with_kg_verdict column)
    pre_pairs = [(_norm(r.get("with_kg_verdict", "")),
                  _norm(r.get("human_verdict", "")))
                 for r in gbf_rows
                 if _norm(r.get("human_verdict", "")) in ("CONF", "REJ", "NEI")
                 and r.get("with_kg_verdict", "")]
    pre_acc, pre_mf1, pre_n = _mf1(pre_pairs)

    # Post-refresh mF1 (fresh live re-run)
    post_pairs = [(_norm(preds_hyb[r["claim_id"]]),
                   _norm(r.get("human_verdict", "")))
                  for r in gbf_rows
                  if r["claim_id"] in preds_hyb
                  and _norm(r.get("human_verdict", "")) in ("CONF", "REJ", "NEI")]
    post_acc, post_mf1, post_n = _mf1(post_pairs)

    # Verdict-level flips (only for rows in both)
    dep_by_cid = {r["claim_id"]: _norm(r.get("with_kg_verdict", ""))
                  for r in gbf_rows}
    flips = sum(1 for cid, v in preds_hyb.items()
                if cid in dep_by_cid and _norm(v) != dep_by_cid[cid])

    print(f"  n(dep) = {pre_n}   n(fresh) = {post_n}")
    print(f"  pre-refresh  Acc / mF1 = {pre_acc:6.2f} / {pre_mf1:6.2f}")
    print(f"  post-refresh Acc / mF1 = {post_acc:6.2f} / {post_mf1:6.2f}")
    print(f"  Δ Acc = {post_acc - pre_acc:+.2f}   "
          f"Δ mF1 = {post_mf1 - pre_mf1:+.2f}   flips = {flips}")

    if dry_run:
        print("  [dry-run] not writing files")
        return dict(llm=llm, mode=mode, n_pre=pre_n, n_post=post_n,
                    pre_acc=pre_acc, pre_mf1=pre_mf1,
                    post_acc=post_acc, post_mf1=post_mf1, flips=flips,
                    wrote=None)

    # Write refreshed CSVs
    suffix = f"refreshed_{ts}"
    hn = p["hyb_name"]

    def _write_csv(fname_suffix, preds):
        out = f"{p['subdir']}/kg_comparison_result_{hn}_hgbf_dst_{fname_suffix}_{suffix}.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["claim_id", "with_kg_verdict", "human_verdict",
                        "answer_verdict", "with_kg_vs_human_is_correct",
                        "without_kg_verdict"])
            for r in gbf_rows:
                cid = r["claim_id"]
                if cid not in preds: continue
                gv = r.get("human_verdict", "")
                w.writerow([cid, preds[cid], gv, r.get("answer_verdict", ""),
                            "TRUE" if preds[cid] == gv else "FALSE",
                            r.get("without_kg_verdict", "")])
        print(f"  wrote: {os.path.basename(out)}")
        return out

    _write_csv("", preds_pure)
    hyb_out = _write_csv("hybrid", preds_hyb)

    mass_out = f"{p['subdir']}/hgbf_masses_{hn}_{suffix}.csv"
    with open(mass_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "human_verdict", "current_verdict",
                    "hybrid_verdict", "m_C", "m_R", "m_theta", "K",
                    "n_compounds", "n_orphan_leaves"])
        for r in gbf_rows:
            cid = r["claim_id"]
            if cid not in preds_pure: continue
            m = masses[cid]
            w.writerow([cid, r.get("human_verdict", ""),
                        preds_pure[cid], preds_hyb[cid],
                        m["m_C"], m["m_R"], m["m_theta"], 0.0,
                        m["n_compounds"], m["n_orphan_leaves"]])
    print(f"  wrote: {os.path.basename(mass_out)}")

    return dict(llm=llm, mode=mode, n_pre=pre_n, n_post=post_n,
                pre_acc=pre_acc, pre_mf1=pre_mf1,
                post_acc=post_acc, post_mf1=post_mf1, flips=flips,
                wrote=os.path.basename(hyb_out))


# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None,
                    help="Comma-separated list of llm/mode pairs (e.g. gpt4.1/gold,gemma/answer)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Refresh timestamp: {ts}")
    print(f"Repo root: {REPO_ROOT}")
    os.chdir(REPO_ROOT)

    cells = CELLS
    if args.only:
        want = set(args.only.split(","))
        cells = [(l, m) for (l, m) in CELLS if f"{l}/{m}" in want]

    results = []
    for llm, mode in cells:
        r = refresh_cell(llm, mode, ts, dry_run=args.dry_run)
        if r: results.append(r)

    # ----- Report -----
    out_txt = f"evaluation_scripts/refresh_all_cells_{ts}.txt"
    out_md = f"evaluation_scripts/refresh_all_cells_{ts}.md"
    lines = [f"# Refresh all cells — {ts}", ""]
    lines.append(f"Ran through current `hgbf_dst.py` code path. "
                 f"Refresh mode: {'DRY-RUN' if args.dry_run else 'WRITE'}. "
                 f"Suffix: `refreshed_{ts}`.\n")
    lines.append("| LLM | Mode | n | Pre Acc/mF1 | Post Acc/mF1 | Δ Acc | Δ mF1 | Flips | File |")
    lines.append("|-----|------|---|-------------|--------------|-------|-------|-------|------|")
    for r in results:
        lines.append(
            f"| {r['llm']} | {r['mode']} | {r['n_post']} | "
            f"{r['pre_acc']:.2f} / {r['pre_mf1']:.2f} | "
            f"**{r['post_acc']:.2f} / {r['post_mf1']:.2f}** | "
            f"{r['post_acc']-r['pre_acc']:+.2f} | "
            f"{r['post_mf1']-r['pre_mf1']:+.2f} | "
            f"{r['flips']} | "
            f"{r['wrote'] or '(dry-run)'} |")

    lines.append("")
    lines.append("Cells with `Δ mF1 = 0.00` and `flips = 0` mean the deployed "
                 "CSV was already in sync with the current code.")

    txt_body = "\n".join(lines)
    with open(out_txt, "w") as f: f.write(txt_body)
    with open(out_md, "w") as f: f.write(txt_body)
    print(f"\nReport: {out_txt}")
    print(f"Report: {out_md}")


if __name__ == "__main__":
    main()
