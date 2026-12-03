#!/usr/bin/env python3
"""
nei_split_analyzer.py
---------------------
Split each GBF-emitted NEI verdict into one of two mechanistically distinct
sub-cases, then generate hybrid-variant result CSVs that route the two
sub-cases differently. Runs entirely on cached CSVs — no LLM calls.

Two flavours of NEI (Yager's rule notation):
  * "ignorance"   -> s_theta dominates (product of per-triple m({C,R}) is
                     high; no source assigned much mass to either singleton)
                     Interpretation: KG lacks evidence for or against the
                     claim. Right fallback: LLM parametric knowledge
                     (Vanilla-LLM's without_kg_verdict).
  * "conflict"    -> K dominates (sources assigned mass to opposing
                     singletons; Yager absorbs K into m({C,R}))
                     Interpretation: KG evidence is contradictory. Right
                     fallback: keep NEI (or LLM-as-judge as a second opinion).

Reconstruction uses α_i = 1 for every triple (no Shafer discounting), so
the s_theta and K values here differ in absolute magnitude from what the
full pipeline computes. The RATIO s_theta / (s_theta + K), which is all we
need for the ignorance-vs-conflict split, is preserved to first order —
discounting scales m_C_i and m_R_i by α_i for every i but leaves the
qualitative ordering of s_theta vs K unchanged. The persisted
`with_kg_verdict` column from kg_comparison_result_*_dst_*.csv remains the
ground-truth confident/NEI decision; this script only classifies the
already-emitted NEI cases.

Outputs (per --output-dir):
  * augmented_<mode>.csv                — original result CSV + new columns:
      pos_mass, neg_mass, s_theta_undisc, conflict_K_undisc, nei_type
  * gbf_confident_only_<mode>.csv       — same schema; NEI rows dropped
                                          (for selective-accuracy evaluation)
  * hybrid_gbf_vanilla_all_nei_<mode>.csv
                                        — with_kg_verdict = GBF's iff
                                          confident, else without_kg_verdict
                                          (Proposal 1a: "any NEI → LLM")
  * hybrid_gbf_vanilla_ignorance_only_<mode>.csv
                                        — with_kg_verdict = GBF's iff
                                          confident; without_kg_verdict iff
                                          NEI-ignorance; NEI iff NEI-conflict
                                          (Proposal 1b: "keep only conflict
                                          as NEI, fallback for ignorance")
  * hybrid_gbf_llmjudge_ignorance_only_<mode>.csv
                                        — same but ignorance -> LLM-as-judge
                                          verdict rather than Vanilla-LLM

Correctness columns (with_kg_vs_answer_is_correct, with_kg_vs_human_is_correct,
with_kg_direct_match) are recomputed for every hybrid variant so the CSVs
plug straight into bootstrap_ci.py without further edits.

Usage:
    python3 nei_split_analyzer.py \
        --scored-triples results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --gbf-csv        results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_<ts>.csv \
        --llm-judge-csv  results/scores_averitec_v2/gpt_llm/kg_comparison_result_docs_llm_direct_<ts>.csv \
        --mode           docs \
        --output-dir     results/scores_averitec_baseline_NEI_split/docs
"""
import argparse
import csv
import glob
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"

# ------------------------------------------------------------------
# Yager reconstruction (undiscounted)
# ------------------------------------------------------------------
def load_scored_triples_by_claim(scored_csv: str) -> Dict[str, List[Dict]]:
    """
    scored_triples_<mode>.csv has one row per (claim, triple) with columns
    including subject/predicate/object/polarity/score/strength/reasoning.
    We only need score (E) and strength (W) for the fusion arithmetic.
    """
    per_claim: Dict[str, List[Dict]] = defaultdict(list)
    with open(scored_csv) as f:
        for row in csv.DictReader(f):
            try:
                E = max(-2.0, min(2.0, float(row.get("score", 0.0))))
                W = max(0.0,  min(1.0, float(row.get("strength", 0.5))))
            except (TypeError, ValueError):
                continue
            per_claim[row["claim_id"]].append({"E": E, "W": W})
    return per_claim


def yager_undiscounted(triples: List[Dict[str, float]]) -> Dict[str, float]:
    """
    Compute Yager-combined masses with α_i = 1 for every triple.

    Returns m_C, m_R, m_theta, K, s_theta, plus pos_mass and neg_mass
    (sum of positive / negative per-triple m contributions) — the latter
    two are additive-baseline signals useful in the paper as a simple
    conflict indicator alongside the multiplicative K.
    """
    if not triples:
        return {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0, "K": 0.0,
                "s_theta": 1.0, "pos_mass": 0.0, "neg_mass": 0.0}
    s_C = 1.0
    s_R = 1.0
    s_th = 1.0
    pos_mass = 0.0
    neg_mass = 0.0
    for t in triples:
        E, W = t["E"], t["W"]
        m_C     = (max(E, 0.0) / 2.0) * W
        m_R     = (max(-E, 0.0) / 2.0) * W
        m_theta = 1.0 - m_C - m_R
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
        pos_mass += m_C
        neg_mass += m_R
    K = 1.0 - s_C - s_R + s_th
    m_theta_fused = s_th + K
    return {
        "m_C": s_C - s_th,
        "m_R": s_R - s_th,
        "m_theta": m_theta_fused,
        "K": K,
        "s_theta": s_th,
        "pos_mass": pos_mass,
        "neg_mass": neg_mass,
    }


def classify_nei(persisted_verdict: str, y: Dict[str, float]) -> str:
    """
    Combine the pipeline-persisted decision with the reconstructed Yager
    masses to bucket every claim into exactly one of five states.

    We trust the persisted with_kg_verdict for the "confident vs NEI" call
    (it went through the full pipeline including Shafer discounting), and
    only sub-classify the NEI cases using our reconstructed s_theta vs K.
    """
    if persisted_verdict == "CONFIRMED":
        return "confident_C"
    if persisted_verdict == "REJECTED":
        return "confident_R"
    if persisted_verdict != NEI:
        return "unknown"        # ERROR or empty rows
    # NEI: split by whether ignorance or conflict is the larger contributor.
    # Guard against total mass ≈ 0 (empty triples): call it ignorance.
    s_theta = y["s_theta"]
    K = y["K"]
    if s_theta + K <= 1e-9:
        return "nei_ignorance"
    return "nei_conflict" if K > s_theta else "nei_ignorance"


# ------------------------------------------------------------------
# CSV loaders / correctness helpers
# ------------------------------------------------------------------
def read_result_csv(path: str) -> List[Dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def recompute_correctness(row: Dict, verdict: str) -> Dict:
    """
    Update every correctness-related column in a row to match a new
    with_kg_verdict, so the CSV can be consumed by bootstrap_ci.py without
    that script needing to know we swapped verdicts.
    """
    ans   = row.get("answer_verdict", "") or ""
    human = row.get("human_verdict", "") or ""
    row["with_kg_verdict"] = verdict
    row["with_kg_vs_answer_is_correct"] = str(verdict == ans and ans != "").lower() if ans else ""
    row["with_kg_vs_human_is_correct"]  = str(verdict == human and human != "").lower() if human else ""
    # Direct-match column: exact string equality (case-insensitive strip)
    def _norm(s: str) -> str: return (s or "").strip().upper()
    row["with_kg_direct_match"] = str(_norm(verdict) == _norm(ans)).lower() if ans else ""
    # LLM-judged accuracy column — we don't rerun the LLM here, so we
    # invalidate it (empty) so any downstream code that reads it and
    # doesn't fall back to vs_answer gets a clear signal.
    row["with_kg_llm_accuracy"] = ""
    row["with_kg_llm_agrees_with_direct"] = ""
    row["with_kg_explanation"]  = f"(nei_split_analyzer variant; original: {row.get('with_kg_verdict','')})"
    row["logical_explanation"]  = ""
    row["kg_helps"] = ""
    row["kg_helps_direct"] = ""
    return row


# ------------------------------------------------------------------
# Hybrid-variant generators
# ------------------------------------------------------------------
def variant_confident_only(rows: List[Dict]) -> List[Dict]:
    """
    Drop every NEI row entirely. The result is the paper's "GBF selective"
    view: what does GBF's accuracy look like on the claims it was actually
    confident about? Reviewer-facing pairing: LLM-as-judge on the SAME
    claim set (build that with a matching claim-id filter downstream).
    """
    return [dict(r) for r in rows if r.get("with_kg_verdict") in ("CONFIRMED", "REJECTED")]


def variant_all_nei_to_vanilla(rows: List[Dict]) -> List[Dict]:
    """Proposal 1a: any NEI → without_kg_verdict."""
    out = []
    for r in rows:
        r = dict(r)
        v = r.get("with_kg_verdict", "")
        if v == NEI:
            r = recompute_correctness(r, r.get("without_kg_verdict", "") or NEI)
        out.append(r)
    return out


def variant_ignorance_to_vanilla(rows: List[Dict], nei_types: Dict[str, str]) -> List[Dict]:
    """
    Proposal 1b: NEI-ignorance → Vanilla-LLM; NEI-conflict stays NEI.
    The label of this ablation ("only-conflicting-evidence stays as NEI")
    is the paper's headline argument for splitting the NEI channel.
    """
    out = []
    for r in rows:
        r = dict(r)
        cid = r.get("claim_id", "")
        if r.get("with_kg_verdict") == NEI and nei_types.get(cid) == "nei_ignorance":
            r = recompute_correctness(r, r.get("without_kg_verdict", "") or NEI)
        out.append(r)
    return out


def variant_ignorance_to_llmjudge(rows: List[Dict],
                                  nei_types: Dict[str, str],
                                  llm_judge_by_cid: Dict[str, str]) -> List[Dict]:
    """
    Same as ignorance_to_vanilla but the ignorance-side fallback is the
    LLM-as-judge verdict (with_kg_verdict from the llm_direct fusion CSV).
    Useful if the LLM's parametric answer is systematically weaker than
    when it also gets to see the raw KG triples.
    """
    out = []
    for r in rows:
        r = dict(r)
        cid = r.get("claim_id", "")
        if r.get("with_kg_verdict") == NEI and nei_types.get(cid) == "nei_ignorance":
            fallback = llm_judge_by_cid.get(cid, r.get("without_kg_verdict", "") or NEI)
            r = recompute_correctness(r, fallback)
        out.append(r)
    return out


def variant_llmjudge_on_confident_subset(rows: List[Dict],
                                        llm_judge_by_cid: Dict[str, str]) -> List[Dict]:
    """
    LLM-as-judge's verdicts, but restricted to only the claims where GBF
    emitted a confident {C}/{R} verdict. Companion to gbf_confident_only:
    together the two CSVs make the "selective accuracy on the SAME subset"
    comparison unambiguous — bootstrap_ci.py joins by claim_id, so a pair
    (GBF-confident, LLMJudge-on-GBF-confident-subset) is guaranteed to
    evaluate both methods on identical claims.

    Each output row has with_kg_verdict = LLM-as-judge's verdict for that
    claim, with correctness columns recomputed. Rows where GBF abstained
    (NEI) are dropped entirely, mirroring gbf_confident_only's coverage.
    """
    out = []
    for r in rows:
        if r.get("with_kg_verdict") not in ("CONFIRMED", "REJECTED"):
            continue
        cid = r.get("claim_id", "")
        r = dict(r)
        r = recompute_correctness(r, llm_judge_by_cid.get(cid, "") or "")
        out.append(r)
    return out


def variant_vanilla_on_confident_subset(rows: List[Dict]) -> List[Dict]:
    """
    Same idea but with Vanilla-LLM's without_kg verdicts. The three-way
    "selective on GBF-confident subset" comparison — GBF vs LLM-as-judge
    vs Vanilla-LLM, all on the same 15–38 % of claims — is the paper's
    Table 3 headline: does GBF's confidence actually mean anything?
    """
    out = []
    for r in rows:
        if r.get("with_kg_verdict") not in ("CONFIRMED", "REJECTED"):
            continue
        r = dict(r)
        r = recompute_correctness(r, r.get("without_kg_verdict", "") or "")
        out.append(r)
    return out


# ------------------------------------------------------------------
# Augmented CSV writer
# ------------------------------------------------------------------
def write_csv_like(rows: List[Dict], template_row: Dict, path: str, extra_fields: List[str]) -> None:
    """
    Write `rows` to `path` preserving the original column order of
    `template_row` and appending `extra_fields` at the end. This keeps
    downstream CSV readers happy while making the new NEI-split columns
    visible in the header.
    """
    fieldnames = list(template_row.keys())
    for f in extra_fields:
        if f not in fieldnames:
            fieldnames.append(f)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            # Add empty strings for missing extra fields on rows that
            # didn't get augmented.
            for k in fieldnames:
                r.setdefault(k, "")
            w.writerow(r)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Split GBF NEI verdicts into ignorance vs conflict, then generate hybrid variant CSVs.")
    parser.add_argument("--scored-triples", type=str, required=True,
                        help="scored_triples_<mode>.csv with per-triple (E, W)")
    parser.add_argument("--gbf-csv", type=str, required=True,
                        help="kg_comparison_result_<mode>_dst_*.csv")
    parser.add_argument("--llm-judge-csv", type=str, default=None,
                        help="Optional kg_comparison_result_<mode>_llm_direct_*.csv; enables the "
                             "hybrid_gbf_llmjudge_ignorance_only variant")
    parser.add_argument("--mode", type=str, required=True, choices=["docs", "gold", "answer"],
                        help="Retrieval mode — used only in output filenames")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Directory for augmented + hybrid variant CSVs")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    scored = load_scored_triples_by_claim(args.scored_triples)
    gbf_rows = read_result_csv(args.gbf_csv)

    llm_judge_by_cid: Dict[str, str] = {}
    if args.llm_judge_csv and os.path.exists(args.llm_judge_csv):
        for r in read_result_csv(args.llm_judge_csv):
            llm_judge_by_cid[r.get("claim_id", "")] = r.get("with_kg_verdict", "") or ""

    # ------------------------------------------------------------------
    # Step 1: reconstruct Yager (undiscounted) per claim, classify NEIs
    # ------------------------------------------------------------------
    nei_types: Dict[str, str] = {}
    fusion_by_cid: Dict[str, Dict] = {}
    for r in gbf_rows:
        cid = r["claim_id"]
        y = yager_undiscounted(scored.get(cid, []))
        fusion_by_cid[cid] = y
        nei_types[cid] = classify_nei(r.get("with_kg_verdict", ""), y)

    # ------------------------------------------------------------------
    # Step 2: emit augmented CSV — every original row + new columns
    # ------------------------------------------------------------------
    augmented = []
    for r in gbf_rows:
        r = dict(r)
        cid = r["claim_id"]
        y = fusion_by_cid[cid]
        r["pos_mass_undisc"]    = f'{y["pos_mass"]:.6f}'
        r["neg_mass_undisc"]    = f'{y["neg_mass"]:.6f}'
        r["s_theta_undisc"]     = f'{y["s_theta"]:.6f}'
        r["conflict_K_undisc"]  = f'{y["K"]:.6f}'
        r["m_theta_undisc"]     = f'{y["m_theta"]:.6f}'
        r["nei_type"]           = nei_types[cid]
        augmented.append(r)

    extra = ["pos_mass_undisc", "neg_mass_undisc", "s_theta_undisc",
             "conflict_K_undisc", "m_theta_undisc", "nei_type"]
    write_csv_like(
        augmented, gbf_rows[0],
        os.path.join(args.output_dir, f"kg_comparison_result_{args.mode}_augmented_{timestamp}.csv"),
        extra_fields=extra,
    )

    # ------------------------------------------------------------------
    # Step 3: emit hybrid-variant CSVs (each looks like a normal method
    # result so bootstrap_ci.py can consume them without changes)
    # ------------------------------------------------------------------
    variants = {
        "gbf_confident_only":                variant_confident_only(gbf_rows),
        "vanilla_on_gbf_confident_subset":   variant_vanilla_on_confident_subset(gbf_rows),
        "hybrid_all_nei_to_vanilla":         variant_all_nei_to_vanilla(gbf_rows),
        "hybrid_ignorance_to_vanilla":       variant_ignorance_to_vanilla(gbf_rows, nei_types),
    }
    if llm_judge_by_cid:
        variants["hybrid_ignorance_to_llmjudge"]    = variant_ignorance_to_llmjudge(gbf_rows, nei_types, llm_judge_by_cid)
        variants["llmjudge_on_gbf_confident_subset"] = variant_llmjudge_on_confident_subset(gbf_rows, llm_judge_by_cid)

    for name, rows in variants.items():
        # Use the mode-tagged filename convention so bootstrap_ci /
        # run_pairwise_bootstrap_ci's discovery matches these files.
        out = os.path.join(
            args.output_dir,
            f"kg_comparison_result_{args.mode}_{name}_{timestamp}.csv",
        )
        write_csv_like(rows, gbf_rows[0], out, extra_fields=extra)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    ctr: Dict[str, int] = defaultdict(int)
    for t in nei_types.values():
        ctr[t] += 1
    total = len(nei_types)
    print(f"\nMode={args.mode}  (n={total} claims)")
    print(f"  confident_C     : {ctr.get('confident_C',0):>4d}  ({100*ctr.get('confident_C',0)/max(total,1):.1f}%)")
    print(f"  confident_R     : {ctr.get('confident_R',0):>4d}  ({100*ctr.get('confident_R',0)/max(total,1):.1f}%)")
    print(f"  nei_ignorance   : {ctr.get('nei_ignorance',0):>4d}  ({100*ctr.get('nei_ignorance',0)/max(total,1):.1f}%)")
    print(f"  nei_conflict    : {ctr.get('nei_conflict',0):>4d}  ({100*ctr.get('nei_conflict',0)/max(total,1):.1f}%)")
    print(f"  unknown/error   : {ctr.get('unknown',0):>4d}")
    print(f"\nWrote augmented + {len(variants)} hybrid variant(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
