#!/usr/bin/env python3
"""
bayesian_threshold_sensitivity.py
---------------------------------

Standalone, repeatable sensitivity sweep over the Bayesian fusion baseline's
CONFIRMED / REJECTED decision thresholds. Uses cached (E_i, W_i) scores from
a scored_triples_<mode>.csv (or .json) file — no LLM calls.

The Bayesian baseline has hardcoded thresholds (posterior > 0.8 → CONFIRMED,
< 0.2 → REJECTED, otherwise NEI). This script re-fuses each claim's cached
scores under a range of alternative thresholds and reports how accuracy and
NEI-verdict rate change. The point is to expose the tuning burden the paper
argues GBF removes: if Bayesian accuracy depends heavily on this cutoff, the
tuning problem is real; if not, we shift the argument to the ignorance/conflict
separation that Bayesian cannot represent regardless.

Usage:
    python3 bayesian_threshold_sensitivity.py \
        --scores-file results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --answers-dir data/averitec/answers \
        --human-eval-file human_eval.csv \
        --output-dir results/scores_averitec_baseline/bayesian_threshold_sensitivity

Output:
    <output-dir>/bayesian_threshold_sensitivity.csv
    <output-dir>/bayesian_threshold_sensitivity.txt

Each row = one threshold configuration; columns include the CONFIRMED /
REJECTED thresholds used, accuracy vs answer, NEI rate, per-class breakdown.
"""
import argparse
import csv
import math
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple


# Threshold configurations to sweep. First tuple = tightest (most conservative),
# last = loosest (most permissive). Middle one is the paper's default (0.2/0.8).
DEFAULT_THRESHOLDS: List[Tuple[float, float]] = [
    (0.10, 0.90),  # very conservative — small NEI band, most claims are decided
    (0.20, 0.80),  # PAPER DEFAULT
    (0.30, 0.70),
    (0.40, 0.60),  # very permissive — wide NEI band, many claims abstain
]

# Same label vocabulary as kg_comparison_verifier.HUMAN_EVAL_LABEL_MAP.
NEI_LABEL = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
HUMAN_EVAL_LABEL_MAP = {
    "supported":                          "CONFIRMED",
    "refuted":                            "REJECTED",
    "not enough evidence":                NEI_LABEL,
    "conflicting evidence/cherrypicking": NEI_LABEL,
}


# ------------------------------------------------------------------
# Fusion — self-contained re-implementation of the Bayesian baseline
# with tunable thresholds. Byte-for-byte the same math as
# kg_comparison_verifier.verify_claim_bayesian; the thresholds are the
# only parameters that vary.
# ------------------------------------------------------------------
def bayesian_fuse(scored_triples: List[Dict], reject_thresh: float, confirm_thresh: float) -> Dict:
    if not scored_triples:
        return {
            "posterior_probability": 0.5,
            "decision": NEI_LABEL,
        }
    prior_odds = 1.0
    posterior_odds = prior_odds
    for td in scored_triples:
        score = td.get("score", 0.0)
        strength = td.get("strength", 0.5)
        log_lr = score * strength
        # Guard against float overflow on large positive sums.
        try:
            lr = math.exp(log_lr)
        except OverflowError:
            lr = float("inf")
        posterior_odds *= lr
    if math.isinf(posterior_odds):
        posterior_probability = 1.0
    else:
        posterior_probability = posterior_odds / (1.0 + posterior_odds)

    if posterior_probability > confirm_thresh:
        decision = "CONFIRMED"
    elif posterior_probability < reject_thresh:
        decision = "REJECTED"
    else:
        decision = NEI_LABEL

    return {
        "posterior_probability": posterior_probability,
        "decision": decision,
    }


# ------------------------------------------------------------------
# Scored-triples loader (matches load_scored_triples_csv in the base)
# ------------------------------------------------------------------
def load_scored_triples(scores_file: str) -> Dict[str, List[Dict]]:
    scores_by_claim: Dict[str, List[Dict]] = {}
    with open(scores_file, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            claim_id = row["claim_id"]
            scores_by_claim.setdefault(claim_id, []).append({
                "score":    float(row.get("score") or 0.0),
                "strength": float(row.get("strength") or 0.5),
            })
    return scores_by_claim


# ------------------------------------------------------------------
# Reference verdicts. If --answers-dir points at expected_answer_<id>.txt
# files, each is parsed for a CONFIRMED/REJECTED/NEI reference; if
# --human-eval-file is a CSV of AVeriTeC-style labels (one per line,
# indexed by row = claim_id), those are used as the human reference.
# ------------------------------------------------------------------
def load_human_verdicts(human_eval_file: Optional[str]) -> Dict[str, str]:
    if not human_eval_file or not os.path.exists(human_eval_file):
        return {}
    verdicts: Dict[str, str] = {}
    with open(human_eval_file, newline='') as f:
        for i, row in enumerate(csv.reader(f)):
            if not row or not row[0].strip():
                continue
            normalised = HUMAN_EVAL_LABEL_MAP.get(row[0].strip().lower())
            if normalised is None:
                continue
            verdicts[str(i)] = normalised
    return verdicts


def load_answer_verdicts(answers_dir: Optional[str]) -> Dict[str, str]:
    """
    Parse expected_answer_<id>.txt for a leading CONFIRMED/REJECTED/NEI hint.
    Falls back to empty dict if the folder isn't provided or files don't
    contain a recognisable verdict token.
    """
    verdicts: Dict[str, str] = {}
    if not answers_dir or not os.path.isdir(answers_dir):
        return verdicts
    for fname in os.listdir(answers_dir):
        if not fname.startswith("expected_answer_") or not fname.endswith(".txt"):
            continue
        cid = fname[len("expected_answer_"):-len(".txt")]
        with open(os.path.join(answers_dir, fname)) as f:
            text = f.read().upper()
        if "CONFIRMED" in text:
            verdicts[cid] = "CONFIRMED"
        elif "REJECTED" in text:
            verdicts[cid] = "REJECTED"
        elif "NOT ENOUGH" in text or "CONFLICT" in text or "INSUFFICIENT" in text:
            verdicts[cid] = NEI_LABEL
    return verdicts


# ------------------------------------------------------------------
# Sweep
# ------------------------------------------------------------------
def run_sweep(
    scores_by_claim: Dict[str, List[Dict]],
    reference_verdicts: Dict[str, str],
    thresholds: List[Tuple[float, float]],
) -> List[Dict]:
    """
    For each threshold config, refuse every claim's cached scores; compute
    accuracy vs the reference verdicts and the CONFIRMED/REJECTED/NEI
    distribution across the resulting verdicts.
    """
    results = []
    for reject_thresh, confirm_thresh in thresholds:
        n_correct = 0
        n_scored = 0
        counts = {"CONFIRMED": 0, "REJECTED": 0, NEI_LABEL: 0}
        for cid, scored in scores_by_claim.items():
            verdict = bayesian_fuse(scored, reject_thresh, confirm_thresh)["decision"]
            counts[verdict] = counts.get(verdict, 0) + 1
            ref = reference_verdicts.get(cid)
            if ref is not None:
                n_scored += 1
                if verdict == ref:
                    n_correct += 1
        n_total = len(scores_by_claim)
        results.append({
            "reject_threshold": reject_thresh,
            "confirm_threshold": confirm_thresh,
            "nei_band_width": confirm_thresh - reject_thresh,
            "n_claims_fused": n_total,
            "n_with_reference": n_scored,
            "accuracy_vs_reference_pct": (n_correct / n_scored * 100) if n_scored else None,
            "confirmed_pct": counts["CONFIRMED"] / n_total * 100 if n_total else 0,
            "rejected_pct": counts["REJECTED"] / n_total * 100 if n_total else 0,
            "nei_pct":       counts[NEI_LABEL] / n_total * 100 if n_total else 0,
        })
    return results


# ------------------------------------------------------------------
# Output
# ------------------------------------------------------------------
def write_csv(results: List[Dict], output_dir: str, timestamp: str, reference_source: str) -> str:
    path = os.path.join(output_dir, f"bayesian_threshold_sensitivity_{timestamp}.csv")
    fieldnames = [
        "reject_threshold", "confirm_threshold", "nei_band_width",
        "n_claims_fused", "n_with_reference", "reference_source",
        "accuracy_vs_reference_pct",
        "confirmed_pct", "rejected_pct", "nei_pct",
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {"reference_source": reference_source}
            row.update(r)
            writer.writerow(row)
    return path


def write_report(results: List[Dict], output_dir: str, timestamp: str, reference_source: str) -> str:
    lines = [
        "BAYESIAN THRESHOLD SENSITIVITY REPORT",
        "=====================================",
        f"Generated: {timestamp}",
        f"Reference verdicts: {reference_source}",
        f"Thresholds swept: {len(results)}",
        "",
    ]
    header = f"  {'reject':>8}  {'confirm':>8}  {'band':>6}   {'accuracy':>10}   {'CONFIRMED':>10}  {'REJECTED':>10}  {'NEI':>10}"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for r in results:
        acc = f"{r['accuracy_vs_reference_pct']:.2f}%" if r['accuracy_vs_reference_pct'] is not None else "N/A"
        lines.append(
            f"  {r['reject_threshold']:>8.2f}  {r['confirm_threshold']:>8.2f}  "
            f"{r['nei_band_width']:>6.2f}   {acc:>10}   "
            f"{r['confirmed_pct']:>9.2f}%  {r['rejected_pct']:>9.2f}%  {r['nei_pct']:>9.2f}%"
        )
    lines.append("")

    if len(results) >= 2:
        accs = [r["accuracy_vs_reference_pct"] for r in results if r["accuracy_vs_reference_pct"] is not None]
        neis = [r["nei_pct"] for r in results]
        if accs:
            lines.append(
                f"Accuracy range across thresholds: "
                f"{min(accs):.2f}% – {max(accs):.2f}% "
                f"(spread {max(accs) - min(accs):.2f}pp)"
            )
        lines.append(f"NEI-rate range: {min(neis):.2f}% – {max(neis):.2f}% (spread {max(neis) - min(neis):.2f}pp)")
        lines.append(
            "Interpretation: a large accuracy range means the Bayesian baseline's "
            "verdicts depend heavily on the tuned thresholds — the calibration "
            "burden the paper argues GBF removes."
        )
    path = os.path.join(output_dir, f"bayesian_threshold_sensitivity_{timestamp}.txt")
    with open(path, 'w') as f:
        f.write("\n".join(lines))
    return path


def main():
    parser = argparse.ArgumentParser(description="Sweep Bayesian fusion thresholds over cached scored triples")
    parser.add_argument("--scores-file", type=str, required=True,
                        help="scored_triples_<mode>.csv produced by kg_comparison_verifier")
    parser.add_argument("--human-eval-file", type=str, default=None,
                        help="human_eval.csv (one label per line, indexed by row = claim_id)")
    parser.add_argument("--answers-dir", type=str, default=None,
                        help="Folder containing expected_answer_<claim_id>.txt for reference verdicts")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Where to write the sensitivity CSV/report")
    parser.add_argument("--thresholds", type=str, default=None,
                        help='Optional custom thresholds, e.g. "0.1,0.9;0.2,0.8;0.3,0.7"')
    args = parser.parse_args()

    scores_by_claim = load_scored_triples(args.scores_file)
    if not scores_by_claim:
        parser.error(f"No scored triples loaded from {args.scores_file}")

    reference_source = "none"
    reference = {}
    human = load_human_verdicts(args.human_eval_file)
    ans = load_answer_verdicts(args.answers_dir)
    # Prefer human eval when both are present.
    if human:
        reference = human
        reference_source = f"human_eval ({args.human_eval_file})"
    elif ans:
        reference = ans
        reference_source = f"expected_answer_*.txt in ({args.answers_dir})"
    else:
        print("WARNING: no reference verdicts loaded — accuracy will be N/A. "
              "Provide --human-eval-file or --answers-dir to get accuracy numbers.")

    if args.thresholds:
        thresholds = []
        for pair in args.thresholds.split(";"):
            parts = pair.split(",")
            if len(parts) != 2:
                parser.error(f"Bad threshold pair: {pair!r}")
            thresholds.append((float(parts[0]), float(parts[1])))
    else:
        thresholds = DEFAULT_THRESHOLDS

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = run_sweep(scores_by_claim, reference, thresholds)
    csv_path = write_csv(results, args.output_dir, timestamp, reference_source)
    txt_path = write_report(results, args.output_dir, timestamp, reference_source)
    print(f"Threshold sensitivity CSV:   {csv_path}")
    print(f"Threshold sensitivity report:{txt_path}")


if __name__ == "__main__":
    main()
