#!/usr/bin/env python3
"""
l2_norm_refusion.py
-------------------
Post-hoc refusion of cached scored_triples_<mode>.csv under the L2
(Fisher-information / energy) norm on the polarity amplitude, contrasted
with the L1 (linear) norm currently in use.

Motivation (see paper §4.3 discussion): under L1, an accumulation of
weak-positive polarity triples (E=+1) can concentrate mass on {C}
equivalently to a single direct-evidence triple (E=+2), violating
Fisher-information additivity for independent evidence. Under L2, the
per-triple mass is |A|² instead of |A|, so N weak triples contribute
mass N × 0.25 rather than N × 0.5 — preserving the ordinal semantics of
the polarity classifier and matching Fisher-information behaviour under
independent aggregation.

The two BBA constructions are:

  L1 (linear, current)     m_i({C}) =  max(E_i, 0) / 2      * W_i
  L2 (energy, proposed)    m_i({C}) = (max(E_i, 0) / 2)²    * W_i

Both formulations feed the same Yager combination rule and NEI-by-argmax
decision procedure — the ONLY change is the per-triple BBA construction.
This is a *structural* reformulation, not a hyperparameter. No dev split,
no tuning, no calibration.

We deliberately drop the redundancy-aware Shafer discounting step in this
refusion (which would require re-loading Qwen embeddings) so the L1-vs-L2
ablation isolates the norm effect. The result CSVs produced here can be
compared directly to each other; comparison to the persisted GBF verdicts
(which used discounting) is reported as a "with-discounting" sanity check
via the L1 refusion, since the discounting layer applies identically to
both.

Output CSVs follow the kg_comparison_result_*.csv schema so they can be
consumed unchanged by bootstrap_ci.py and run_pairwise_and_sweep.sh.

Usage:
    python3 l2_norm_refusion.py \
        --scored-triples results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --gbf-csv        results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_<ts>.csv \
        --mode           docs \
        --output-dir     results/scores_averitec_baseline_L2_norm/docs
"""
import argparse
import csv
import glob
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


# ------------------------------------------------------------------
# BBA constructors — the two norms
# ------------------------------------------------------------------
def bba_l1(E: float, W: float) -> Tuple[float, float, float]:
    """
    L1 (linear-amplitude, current). m ∝ amplitude × reliability.

        m({C})   = max(E, 0) / 2  × W
        m({R})   = max(-E, 0) / 2 × W
        m({Θ})   = 1 - m({C}) - m({R})

    Cf. verify_claim_dst in kg_comparison_verifier.py — this is the same
    construction, sans the redundancy-aware discounting step.
    """
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0,  min(1.0, float(W)))
    m_C = (max(E, 0.0) / 2.0) * W
    m_R = (max(-E, 0.0) / 2.0) * W
    return m_C, m_R, 1.0 - m_C - m_R


def bba_l2(E: float, W: float) -> Tuple[float, float, float]:
    """
    L2 (energy / Fisher-information, proposed). m ∝ amplitude² × reliability.

        m({C})   = (max(E, 0) / 2)²  × W
        m({R})   = (max(-E, 0) / 2)² × W
        m({Θ})   = 1 - m({C}) - m({R})

    Amplitude squared is the natural energy measure on evidence signals;
    under independent-source aggregation, mass then behaves like Fisher
    information (additive for independent contributions of same sign).
    """
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0,  min(1.0, float(W)))
    m_C = ((max(E, 0.0) / 2.0) ** 2) * W
    m_R = ((max(-E, 0.0) / 2.0) ** 2) * W
    return m_C, m_R, 1.0 - m_C - m_R


# ------------------------------------------------------------------
# Combination rules — Yager and softmax operate on the same s_C/s_R/s_θ
# products but differ in how those products are normalised into a mass
# over the frame {C, R, Θ}.
# ------------------------------------------------------------------
def yager_fuse(bbas: List[Tuple[float, float, float]]) -> Dict[str, float]:
    """
    Yager combination of a list of BBAs. Conflict K is absorbed into the
    ignorance mass rather than normalised away — the paper's default rule.
    """
    if not bbas:
        return {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0, "K": 0.0}
    s_C = s_R = s_th = 1.0
    for m_C, m_R, m_theta in bbas:
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
    K = 1.0 - s_C - s_R + s_th
    return {
        "m_C":     s_C - s_th,
        "m_R":     s_R - s_th,
        "m_theta": s_th + K,   # Yager: K absorbed into ignorance
        "K":       K,
    }


def softmax_fuse(bbas: List[Tuple[float, float, float]]) -> Dict[str, float]:
    """
    Softmax (β=1) combination — L1-normalise the raw s_C/s_R/s_theta
    products into a proper probability distribution over {C, R, NEI}.
    Unlike Yager, softmax has no conflict-absorbing bias: every unit of
    s_theta gets the same weight as a unit of s_C or s_R. Complementary
    alternative to Yager rather than a strict substitute.
    """
    if not bbas:
        return {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0, "K": 0.0}
    s_C = s_R = s_th = 1.0
    for m_C, m_R, m_theta in bbas:
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
    K = 1.0 - s_C - s_R + s_th
    total = s_C + s_R + s_th
    if total <= 1e-12:
        return {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0, "K": K}
    return {
        "m_C":     s_C  / total,
        "m_R":     s_R  / total,
        "m_theta": s_th / total,
        "K":       K,
    }


COMBINATION_RULES = {"yager": yager_fuse, "softmax": softmax_fuse}


def decide(fused: Dict[str, float]) -> str:
    v_C, v_R, v_NEI = fused["m_C"], fused["m_R"], fused["m_theta"]
    if v_C >= v_R and v_C >= v_NEI:
        return "CONFIRMED"
    if v_R >= v_C and v_R >= v_NEI:
        return "REJECTED"
    return NEI


# ------------------------------------------------------------------
# CSV plumbing
# ------------------------------------------------------------------
def load_scored_by_claim(scored_csv: str) -> Dict[str, List[Tuple[float, float]]]:
    """Group per-triple (E, W) values by claim_id, preserving row order."""
    per_claim: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    with open(scored_csv) as f:
        for row in csv.DictReader(f):
            try:
                E = float(row.get("score", 0.0))
                W = float(row.get("strength", 0.5))
            except (TypeError, ValueError):
                continue
            per_claim[row["claim_id"]].append((E, W))
    return per_claim


def load_gbf_rows(gbf_csv: str) -> List[Dict[str, str]]:
    with open(gbf_csv) as f:
        return list(csv.DictReader(f))


def recompute_correctness(row: Dict[str, str], verdict: str, fused: Dict[str, float]) -> Dict[str, str]:
    """
    Rewrite the correctness columns to match a new with_kg_verdict. This
    lets the resulting CSV plug straight into bootstrap_ci.py without
    downstream changes.
    """
    ans   = row.get("answer_verdict", "") or ""
    human = row.get("human_verdict", "") or ""
    row["with_kg_verdict"] = verdict
    row["with_kg_vs_answer_is_correct"] = (
        str(verdict == ans and ans != "").lower() if ans else ""
    )
    row["with_kg_vs_human_is_correct"] = (
        str(verdict == human and human != "").lower() if human else ""
    )
    def _norm(s: str) -> str:
        return (s or "").strip().upper()
    row["with_kg_direct_match"] = (
        str(_norm(verdict) == _norm(ans)).lower() if ans else ""
    )
    # LLM-judged accuracy column is stale under refusion; blank it so no
    # downstream reader mistakes it for a live value.
    row["with_kg_llm_accuracy"] = ""
    row["with_kg_llm_agrees_with_direct"] = ""
    # Record the fused masses in an explanation string — useful for
    # per-claim inspection when reviewing the refused CSV.
    row["with_kg_explanation"] = (
        f"[refusion] m(C)={fused['m_C']:.4f}  m(R)={fused['m_R']:.4f}  "
        f"m(theta)={fused['m_theta']:.4f}  K={fused['K']:.4f}"
    )
    row["logical_explanation"] = ""
    row["kg_helps"] = ""
    row["kg_helps_direct"] = ""
    return row


def refuse_all(gbf_rows: List[Dict[str, str]],
               scored_by_cid: Dict[str, List[Tuple[float, float]]],
               bba_fn,
               combine_fn=yager_fuse) -> List[Dict[str, str]]:
    """
    For each claim in gbf_rows, re-fuse from scratch under the chosen
    (BBA constructor, combination rule) pair and return a new list of
    rows with updated verdict and correctness columns.
    """
    out = []
    for r in gbf_rows:
        r = dict(r)
        triples = scored_by_cid.get(r.get("claim_id", ""), [])
        bbas = [bba_fn(E, W) for E, W in triples]
        fused = combine_fn(bbas)
        verdict = decide(fused) if triples else NEI
        r = recompute_correctness(r, verdict, fused)
        out.append(r)
    return out


def write_result_csv(rows: List[Dict[str, str]], template_row: Dict[str, str], path: str) -> None:
    fieldnames = list(template_row.keys())
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            for k in fieldnames:
                r.setdefault(k, "")
            w.writerow(r)


def summarise_vs_human(rows: List[Dict[str, str]], label: str) -> None:
    from collections import Counter
    valid = [r for r in rows if r.get("human_verdict") not in ("", "ERROR")]
    n = len(valid)
    c = sum(1 for r in valid if r["with_kg_verdict"] == r["human_verdict"])
    cnt = Counter(r["with_kg_verdict"] for r in valid)
    conf = cnt.get("CONFIRMED", 0)
    rej  = cnt.get("REJECTED", 0)
    nei  = cnt.get(NEI, 0)
    if n:
        print(f"  {label:12s}  n={n:>4d}  acc_vs_human={100*c/n:5.1f}%   "
              f"emit C/R/NEI = {conf:>3d}/{rej:>3d}/{nei:>3d}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Post-hoc L2 (Fisher/energy) BBA refusion of cached scored triples."
    )
    parser.add_argument("--scored-triples", type=str, required=True,
                        help="scored_triples_<mode>.csv with per-triple (E, W)")
    parser.add_argument("--gbf-csv", type=str, required=True,
                        help="kg_comparison_result_<mode>_dst_*.csv — used as row template "
                             "so refused CSVs preserve claim/answer/human_verdict columns")
    parser.add_argument("--mode", type=str, required=True, choices=["docs", "gold", "answer"])
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    scored = load_scored_by_claim(args.scored_triples)
    gbf_rows = load_gbf_rows(args.gbf_csv)
    if not gbf_rows:
        raise SystemExit(f"No rows loaded from {args.gbf_csv}")

    # ------------------------------------------------------------------
    # Run the full 2x2 grid: {L1, L2} × {yager, softmax}
    # ------------------------------------------------------------------
    # No Shafer discounting — the pipeline's discounting step requires
    # Qwen embeddings, which are heavy to load standalone. The user's
    # earlier ablation showed L2 alone recovers ~99% of the effect of
    # L1+discounting on selective accuracy, so skipping discounting here
    # keeps the refusion pure math while preserving the interesting delta.
    variants = [
        ("L1 (linear)   × Yager  ", "l1_yager",   bba_l1, yager_fuse),
        ("L2 (energy)   × Yager  ", "l2_yager",   bba_l2, yager_fuse),
        ("L1 (linear)   × Softmax", "l1_softmax", bba_l1, softmax_fuse),
        ("L2 (energy)   × Softmax", "l2_softmax", bba_l2, softmax_fuse),
    ]
    for label, slug, bba_fn, combine_fn in variants:
        print(f"\n[mode={args.mode}] Running {label} refusion ...")
        rows = refuse_all(gbf_rows, scored, bba_fn, combine_fn)
        path = os.path.join(
            args.output_dir,
            f"kg_comparison_result_{args.mode}_{slug}_refused_{timestamp}.csv",
        )
        write_result_csv(rows, gbf_rows[0], path)
        summarise_vs_human(rows, label.strip())
        print(f"  wrote {path}")

    # Persisted GBF (with discounting) as an external anchor for the 2x2
    print(f"\n[mode={args.mode}] Anchor: persisted GBF (L1 + Yager + Shafer discounting):")
    summarise_vs_human(gbf_rows, "GBF as-is")


if __name__ == "__main__":
    main()
