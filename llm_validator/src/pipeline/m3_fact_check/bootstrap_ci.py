#!/usr/bin/env python3
"""
bootstrap_ci.py
---------------

Paired bootstrap confidence intervals over kg_comparison_result_*.csv
files, for the paper's task A4.

Given two result CSVs (produced by kg_comparison_verifier / ablation_kg_verifier
runs), computes:

    - Point accuracy of each method vs answer_verdict and vs human_verdict
    - 95% CI on the accuracy of each method
    - Paired 95% CI on the accuracy difference (method_A - method_B)
    - Approximate two-sided p-value (from the bootstrap CI of the difference)

Paired means the same claim indices are resampled for both methods each
iteration, so the comparison controls for claim-difficulty variance. Only
claims present in BOTH result files with the same claim_id contribute.

Usage:
    python3 bootstrap_ci.py \
        --file-a results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_XXXX.csv \
        --file-b results/scores_averitec_v2/gpt_bayesian/kg_comparison_result_docs_bayesian_XXXX.csv \
        --output-dir results/scores_averitec_baseline/bootstrap_ci \
        --n-resamples 1000 \
        --seed 42

    # Compare many pairs at once (each pair produces one row in the summary CSV):
    python3 bootstrap_ci.py --pairs pairs.txt --output-dir ...

Uses only the Python standard library (no numpy dependency needed).
"""
import argparse
import csv
import os
import random
from datetime import datetime
from typing import Dict, List, Optional, Tuple


# REPO_ROOT is used to resolve RELATIVE paths inside pairs.txt (see
# read_pairs_file). Relative paths are the durable format — a pairs.txt
# generated in one filesystem (e.g., a container, a colleague's laptop)
# works unchanged in another as long as the repo layout is the same.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))


TRUE_STR = {"true", "1", "yes", "t"}

# Verdict vocabulary the pipeline emits. Per-class F1 is reported over these
# three, matching AVeriTeC Table 4 conventions (S, R, C/N collapsed into NEI
# for our upstream evaluation, matching HUMAN_EVAL_LABEL_MAP in
# kg_comparison_verifier.py).
VERDICT_CLASSES = ["CONFIRMED", "REJECTED", "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"]


# ------------------------------------------------------------------
# Retrieval-quality conditioning (analogous to AVeriTeC Table 3's
# Hungarian-METEOR threshold λ). Instead of matching to gold evidence
# — which we don't have in the AVeriTeC gold-QA form — we use the
# GBF scoring framework's own signal:
#
#     q(claim) = max over retrieved triples of ( |E_t| / 2 ) * W_t
#
# This is the maximum single-triple mass any GBF variant would assign
# to {C} or {R} before combination. A claim with q = 0 has *every*
# retrieved triple scored as neutral (E = 0) or zero-weight (W = 0)
# — retrieval found nothing decidable — matching the informal rule
# "if all triples are neutral and below weight threshold, retrieval
# is literally irrelevant". Reporting accuracy at multiple λ values
# mirrors AVeriTeC's Table 3.
# ------------------------------------------------------------------
def load_retrieval_quality_from_scored_triples(scores_file: str) -> Dict[str, float]:
    """
    Read a scored_triples_<mode>.csv and return per-claim retrieval quality:

        q(claim) = max over rows for that claim of ( |score| / 2 ) * strength

    where `score` = E_i ∈ [-2, 2] and `strength` = W_i ∈ [0, 1] as written
    by kg_comparison_verifier.save_scored_triples_csv.
    """
    out: Dict[str, float] = {}
    with open(scores_file, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("claim_id")
            if not cid:
                continue
            try:
                E = float(row.get("score") or 0.0)
                W = float(row.get("strength") or 0.5)
            except ValueError:
                continue
            E = max(-2.0, min(2.0, E))
            W = max(0.0, min(1.0, W))
            q = (abs(E) / 2.0) * W
            prev = out.get(cid, 0.0)
            if q > prev:
                out[cid] = q
    return out

# Short labels used in text report headers so tables stay readable.
VERDICT_SHORT = {
    "CONFIRMED": "CONF",
    "REJECTED": "REJ",
    "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE": "NEI",
}


def _to_bool(value) -> Optional[bool]:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s == "":
        return None
    if s in TRUE_STR:
        return True
    return False


def load_verdicts_and_correctness(csv_path: str) -> Dict[str, Dict]:
    """
    Read a kg_comparison_result_*.csv and return per-claim:
      - "vs_answer" bool correctness (if column present)
      - "vs_human"  bool correctness (if column present)
      - "with_kg_verdict":  the model's emitted verdict string
      - "answer_verdict":   the answer_verdict reference string (if column present)
      - "human_verdict":    the human_verdict reference string (if column present)

    Returned shape:
        { claim_id: {
              "vs_answer":       True/False (optional),
              "vs_human":        True/False (optional),
              "predicted":       "CONFIRMED"/"REJECTED"/"INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE",
              "answer_verdict":  same-space string (optional),
              "human_verdict":   same-space string (optional),
          } }
    """
    out: Dict[str, Dict] = {}
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("claim_id")
            if cid is None:
                continue
            # Skip ERROR rows the pipeline occasionally leaves behind
            if row.get("with_kg_verdict") == "ERROR":
                continue

            entry: Dict = {"predicted": row.get("with_kg_verdict", "")}

            v = _to_bool(row.get("with_kg_vs_answer_is_correct"))
            if v is None:
                v = _to_bool(row.get("with_kg_LLM_is_correct"))
            if v is not None:
                entry["vs_answer"] = v

            v_h = _to_bool(row.get("with_kg_vs_human_is_correct"))
            if v_h is not None:
                entry["vs_human"] = v_h

            av = row.get("answer_verdict")
            if av:
                entry["answer_verdict"] = av
            hv = row.get("human_verdict")
            if hv:
                entry["human_verdict"] = hv

            out[cid] = entry
    return out


# Backwards-compat alias: existing helpers still use load_correctness_by_claim
# for the accuracy CI path. Rewire it to derive a slim view from the richer
# loader above so no downstream code has to change.
def load_correctness_by_claim(csv_path: str) -> Dict[str, Dict[str, bool]]:
    rich = load_verdicts_and_correctness(csv_path)
    slim: Dict[str, Dict[str, bool]] = {}
    for cid, entry in rich.items():
        d = {}
        if "vs_answer" in entry:
            d["vs_answer"] = entry["vs_answer"]
        if "vs_human" in entry:
            d["vs_human"] = entry["vs_human"]
        if d:
            slim[cid] = d
    return slim


# ------------------------------------------------------------------
# Per-class precision/recall/F1 (AVeriTeC Table 4 conventions)
# ------------------------------------------------------------------
def _f1(p: float, r: float) -> float:
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def per_class_prf(
    predicted: List[str],
    reference: List[str],
    classes: List[str] = VERDICT_CLASSES,
) -> Dict[str, Dict[str, float]]:
    """
    Precision / recall / F1 per class + macro-F1, computed like AVeriTeC's
    Table 4: F1 per label {S, R, C, N} plus the macro-average across labels.
    We collapse C and N into one INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE
    label upstream (see HUMAN_EVAL_LABEL_MAP), so the class list here is
    {CONFIRMED, REJECTED, NEI}.
    """
    assert len(predicted) == len(reference), "predicted/reference must be same length"
    out: Dict[str, Dict[str, float]] = {}
    f1s = []
    for cls in classes:
        tp = sum(1 for p, r in zip(predicted, reference) if p == cls and r == cls)
        fp = sum(1 for p, r in zip(predicted, reference) if p == cls and r != cls)
        fn = sum(1 for p, r in zip(predicted, reference) if p != cls and r == cls)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = _f1(precision, recall)
        out[cls] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1s.append(f1)
    out["_macro"] = {"f1": sum(f1s) / len(f1s) if f1s else 0.0}
    return out


def paired_bootstrap_ci(
    correct_a: List[bool],
    correct_b: List[bool],
    n_resamples: int,
    ci_pct: float = 95.0,
    seed: Optional[int] = None,
) -> Dict:
    """
    Paired bootstrap CI on accuracy(a) - accuracy(b) using shared claim indices
    per resample. Returns point accuracies (a, b), the mean bootstrap diff,
    its (2.5, 97.5) percentile CI, and an approximate two-sided p-value from
    the fraction of resamples whose diff crosses zero.

    correct_a[i] and correct_b[i] must refer to the SAME claim.
    """
    n = len(correct_a)
    assert n == len(correct_b), "paired arrays must have equal length"
    if n == 0:
        return {
            "n": 0,
            "acc_a_pct": None, "acc_b_pct": None,
            "diff_pct": None, "diff_lo_pct": None, "diff_hi_pct": None,
            "p_value": None,
        }
    rng = random.Random(seed)

    a_arr = correct_a
    b_arr = correct_b
    acc_a = sum(a_arr) / n
    acc_b = sum(b_arr) / n
    obs_diff = acc_a - acc_b

    diffs = []
    n_neg_or_zero = 0  # for p-value: how often does the diff have opposite sign of observed
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = sum(a_arr[i] for i in idx) / n
        sb = sum(b_arr[i] for i in idx) / n
        diff = sa - sb
        diffs.append(diff)
        # Two-sided: count resamples where the sign is opposite the observed
        # (or exactly zero) — the fraction is a bootstrap p-value proxy.
        if (obs_diff > 0 and diff <= 0) or (obs_diff < 0 and diff >= 0) or (obs_diff == 0):
            n_neg_or_zero += 1

    diffs.sort()
    alpha = (100 - ci_pct) / 2 / 100
    lo_idx = int(alpha * n_resamples)
    hi_idx = int((1 - alpha) * n_resamples) - 1
    lo_idx = max(0, min(lo_idx, n_resamples - 1))
    hi_idx = max(0, min(hi_idx, n_resamples - 1))
    diff_lo = diffs[lo_idx]
    diff_hi = diffs[hi_idx]

    # 2-sided p-value via reflection around 0
    p_value = 2 * n_neg_or_zero / n_resamples
    p_value = min(p_value, 1.0)

    return {
        "n": n,
        "acc_a_pct": acc_a * 100,
        "acc_b_pct": acc_b * 100,
        "diff_pct": obs_diff * 100,
        "diff_lo_pct": diff_lo * 100,
        "diff_hi_pct": diff_hi * 100,
        "p_value": p_value,
    }


def compare_pair(
    file_a: str,
    file_b: str,
    label_a: str,
    label_b: str,
    n_resamples: int,
    seed: Optional[int],
    retrieval_quality: Optional[Dict[str, float]] = None,
    min_retrieval_quality: float = 0.0,
) -> List[Dict]:
    """
    Returns two rows (one per reference: vs_answer, vs_human) each carrying:
      - the paired bootstrap CI on accuracy difference (same as before)
      - per-class precision/recall/F1 for both methods (AVeriTeC Table 4 style)
      - macro-F1 for both methods
    """
    a = load_verdicts_and_correctness(file_a)
    b = load_verdicts_and_correctness(file_b)
    shared = sorted(set(a.keys()) & set(b.keys()))

    # AVeriTeC-Table-3-style conditioning on retrieval quality. Drop claims
    # where our retrieval-quality proxy fell below λ before *anything* else
    # (accuracy, CI, per-class F1). n_dropped_by_retrieval is reported so
    # the paragraph in the paper can say "X% of claims excluded due to
    # retrieval failure at λ = ..." — same convention AVeriTeC uses.
    n_before_filter = len(shared)
    if retrieval_quality is not None and min_retrieval_quality > 0.0:
        shared = [
            cid for cid in shared
            if retrieval_quality.get(cid, 0.0) >= min_retrieval_quality
        ]
    n_dropped_by_retrieval = n_before_filter - len(shared)

    reference_column = {"vs_answer": "answer_verdict", "vs_human": "human_verdict"}

    rows = []
    for key in ("vs_answer", "vs_human"):
        # Restrict to claims where both files carry the boolean correctness
        # signal AND the reference-verdict string is available for computing
        # per-class F1. Falling back to the correctness-only subset when the
        # reference-verdict column is missing keeps existing runs working.
        ref_col = reference_column[key]
        usable = [cid for cid in shared if key in a[cid] and key in b[cid]]

        ca = [a[cid][key] for cid in usable]
        cb = [b[cid][key] for cid in usable]
        ci = paired_bootstrap_ci(ca, cb, n_resamples=n_resamples, seed=seed)

        row: Dict = {
            "label_a": label_a, "label_b": label_b,
            "reference": key,
            "file_a": file_a, "file_b": file_b,
            "min_retrieval_quality": min_retrieval_quality,
            "n_before_retrieval_filter": n_before_filter,
            "n_dropped_by_retrieval": n_dropped_by_retrieval,
            **ci,
        }

        # Per-class F1 (Table-4 style). Both methods evaluated against the same
        # reference verdict string, over the same shared usable claims.
        with_ref = [cid for cid in usable if a[cid].get(ref_col) and b[cid].get(ref_col)]
        if with_ref:
            # Reference is the same for both methods on a given claim; we take
            # it from A but assert equality with B to catch data drift.
            preds_a = [a[cid]["predicted"] for cid in with_ref]
            preds_b = [b[cid]["predicted"] for cid in with_ref]
            refs = [a[cid][ref_col] for cid in with_ref]
            # Sanity check: same reference in both files (should always hold).
            mismatched = [cid for cid in with_ref if a[cid].get(ref_col) != b[cid].get(ref_col)]
            if mismatched:
                # Not fatal — just note it so the report can flag the drift.
                row["reference_drift_n"] = len(mismatched)
            prf_a = per_class_prf(preds_a, refs)
            prf_b = per_class_prf(preds_b, refs)
            row["n_with_reference_verdict"] = len(with_ref)
            row["prf_a"] = prf_a
            row["prf_b"] = prf_b
        else:
            row["n_with_reference_verdict"] = 0
            row["prf_a"] = None
            row["prf_b"] = None

        rows.append(row)
    return rows


def read_pairs_file(pairs_path: str, repo_root: Optional[str] = None) -> List[Tuple[str, str, str, str]]:
    """
    Tab- or comma-separated lines: label_a\tfile_a\tlabel_b\tfile_b
    Lines starting with # are ignored.

    Paths in the pairs file may be absolute OR relative. Absolute paths are
    used as-is (kept for backward compatibility with any pre-existing pairs
    files). Relative paths are resolved against `repo_root` — this is what
    run_pairwise_bootstrap_ci.py now emits, so the same pairs.txt works from
    any machine as long as the repo layout matches.

    `repo_root` defaults to this module's own REPO_ROOT, which is stable
    regardless of the caller's cwd.
    """
    root = repo_root if repo_root is not None else REPO_ROOT

    def _resolve(p: str) -> str:
        p = p.strip()
        return p if os.path.isabs(p) else os.path.abspath(os.path.join(root, p))

    result = []
    with open(pairs_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split(",")
            if len(parts) != 4:
                raise ValueError(f"Bad pairs line: {line!r}")
            label_a, file_a, label_b, file_b = (p.strip() for p in parts)
            result.append((label_a, _resolve(file_a), label_b, _resolve(file_b)))
    return result


def _prf_columns_for(label: str, cls_shorts: List[str]) -> List[str]:
    """Column names for one method's per-class F1 block. `label` is 'a' or 'b'."""
    cols = []
    for short in cls_shorts:
        cols += [
            f"{short}_p_{label}",
            f"{short}_r_{label}",
            f"{short}_f1_{label}",
            f"{short}_sup_{label}",
        ]
    cols.append(f"macroF1_{label}")
    return cols


def _flatten_prf(prf: Optional[Dict], label: str) -> Dict[str, Optional[float]]:
    """Turn a per_class_prf() output into flat columns for CSV writing."""
    out: Dict[str, Optional[float]] = {}
    if not prf:
        for short in VERDICT_SHORT.values():
            out[f"{short}_p_{label}"] = None
            out[f"{short}_r_{label}"] = None
            out[f"{short}_f1_{label}"] = None
            out[f"{short}_sup_{label}"] = None
        out[f"macroF1_{label}"] = None
        return out
    for cls, short in VERDICT_SHORT.items():
        stats = prf.get(cls, {})
        out[f"{short}_p_{label}"]   = stats.get("precision")
        out[f"{short}_r_{label}"]   = stats.get("recall")
        out[f"{short}_f1_{label}"]  = stats.get("f1")
        out[f"{short}_sup_{label}"] = stats.get("support")
    out[f"macroF1_{label}"] = prf.get("_macro", {}).get("f1")
    return out


def write_csv(rows: List[Dict], output_dir: str, timestamp: str) -> str:
    path = os.path.join(output_dir, f"bootstrap_ci_{timestamp}.csv")
    cls_shorts = list(VERDICT_SHORT.values())
    fieldnames = (
        [
            "label_a", "label_b", "reference", "n", "n_with_reference_verdict",
            "min_retrieval_quality", "n_before_retrieval_filter", "n_dropped_by_retrieval",
            "acc_a_pct", "acc_b_pct",
            "diff_pct", "diff_lo_pct", "diff_hi_pct",
            "p_value",
        ]
        + _prf_columns_for("a", cls_shorts)
        + _prf_columns_for("b", cls_shorts)
        + ["file_a", "file_b"]
    )
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out_row = {k: r.get(k) for k in fieldnames if not k.startswith(("CONF_", "REJ_", "NEI_", "macroF1_"))}
            out_row.update(_flatten_prf(r.get("prf_a"), "a"))
            out_row.update(_flatten_prf(r.get("prf_b"), "b"))
            writer.writerow(out_row)
    return path


def _prf_block(prf: Optional[Dict], label: str) -> List[str]:
    """
    Render a per_class_prf() dict as AVeriTeC-Table-4-style rows:
        method      CONF-P  CONF-R  CONF-F1  REJ-P  REJ-R  REJ-F1  NEI-P  NEI-R  NEI-F1  macro-F1
    """
    if not prf:
        return [f"    {label}:  no reference verdict available"]
    parts = [f"    {label}:"]
    for cls, short in VERDICT_SHORT.items():
        stats = prf.get(cls, {})
        p = stats.get("precision", 0.0) * 100
        r = stats.get("recall", 0.0) * 100
        f = stats.get("f1", 0.0) * 100
        support = stats.get("support", 0)
        parts.append(
            f"      {short:>4}   P={p:6.2f}%   R={r:6.2f}%   F1={f:6.2f}%   (support={support})"
        )
    macro = prf.get("_macro", {}).get("f1", 0.0) * 100
    parts.append(f"      macro-F1 = {macro:.2f}%")
    return parts


def write_report(rows: List[Dict], output_dir: str, timestamp: str, n_resamples: int) -> str:
    lines = [
        "PAIRED BOOTSTRAP CI REPORT",
        "==========================",
        f"Generated: {timestamp}",
        f"Resamples: {n_resamples}",
        "",
        "Format per comparison:",
        "  - Paired bootstrap CI on accuracy difference (headline)",
        "  - Per-class precision / recall / F1 for each method",
        "    (AVeriTeC Table 4 conventions: CONFIRMED, REJECTED, NEI + macro-F1)",
        "",
    ]
    for r in rows:
        lines.append(f"--- {r['label_a']}  vs  {r['label_b']}   ({r['reference']}) ---")
        # AVeriTeC-Table-3-style retrieval conditioning report
        lam = r.get("min_retrieval_quality", 0.0)
        n_dropped = r.get("n_dropped_by_retrieval", 0)
        n_before = r.get("n_before_retrieval_filter", r["n"])
        if lam > 0.0:
            pct_dropped = (n_dropped / n_before * 100) if n_before else 0.0
            lines.append(
                f"  Retrieval conditioning: λ = {lam:.2f}   "
                f"dropped {n_dropped}/{n_before} ({pct_dropped:.1f}%) claims where "
                f"max_t (|E|/2)*W < λ"
            )
        else:
            lines.append("  Retrieval conditioning: λ = 0 (no filter)")
        lines.append(f"  n paired claims: {r['n']}")
        if r["acc_a_pct"] is None:
            lines.append("  no comparable rows found")
            lines.append("")
            continue

        # Headline accuracy block (unchanged)
        lines.append(f"  Accuracy A ({r['label_a']}):  {r['acc_a_pct']:.2f}%")
        lines.append(f"  Accuracy B ({r['label_b']}):  {r['acc_b_pct']:.2f}%")
        lines.append(
            f"  Diff (A - B): {r['diff_pct']:+.2f} pp   "
            f"95% CI: [{r['diff_lo_pct']:+.2f}, {r['diff_hi_pct']:+.2f}]   "
            f"p ≈ {r['p_value']:.3f}"
        )
        significant = (r["diff_lo_pct"] > 0) or (r["diff_hi_pct"] < 0)
        lines.append("  Statistically significant at 95%: " + ("YES" if significant else "no"))

        # Per-class F1 block (new; AVeriTeC Table 4 style)
        n_ref = r.get("n_with_reference_verdict", 0)
        if n_ref > 0:
            lines.append(f"  Per-class precision/recall/F1  (n with reference verdict = {n_ref}):")
            lines.extend(_prf_block(r.get("prf_a"), r["label_a"]))
            lines.extend(_prf_block(r.get("prf_b"), r["label_b"]))
            drift = r.get("reference_drift_n", 0)
            if drift:
                lines.append(f"  Note: reference verdict differed between file_a and file_b on {drift} claim(s)")
        else:
            lines.append("  (per-class F1 unavailable — reference verdict column missing on this run)")
        lines.append("")

    path = os.path.join(output_dir, f"bootstrap_ci_{timestamp}.txt")
    with open(path, 'w') as f:
        f.write("\n".join(lines))
    return path


def main():
    parser = argparse.ArgumentParser(description="Paired bootstrap CI over accuracy on two kg_comparison_result CSVs")
    parser.add_argument("--file-a", type=str, default=None, help="First kg_comparison_result_*.csv")
    parser.add_argument("--label-a", type=str, default="method_a", help="Short label for method A")
    parser.add_argument("--file-b", type=str, default=None, help="Second kg_comparison_result_*.csv")
    parser.add_argument("--label-b", type=str, default="method_b", help="Short label for method B")
    parser.add_argument("--pairs", type=str, default=None,
                        help="Optional pairs file (label_a,file_a,label_b,file_b per line) for many comparisons")
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--scores-file", type=str, default=None,
        help="scored_triples_<mode>.csv used to derive per-claim retrieval "
             "quality q(claim) = max over triples of (|E|/2)*W. Required "
             "with --min-retrieval-quality."
    )
    parser.add_argument(
        "--min-retrieval-quality", type=float, default=0.0,
        help="Drop claims where q(claim) < this threshold, before computing "
             "accuracy CIs and per-class F1. Analogous to AVeriTeC's λ on "
             "Hungarian METEOR. 0.0 = no filtering (default)."
    )
    args = parser.parse_args()

    retrieval_quality = None
    if args.scores_file:
        retrieval_quality = load_retrieval_quality_from_scored_triples(args.scores_file)
        print(f"Loaded retrieval quality for {len(retrieval_quality)} claims "
              f"from {args.scores_file}")
    elif args.min_retrieval_quality > 0.0:
        parser.error("--min-retrieval-quality > 0 requires --scores-file")

    pairs = []
    if args.pairs:
        pairs = read_pairs_file(args.pairs)
    if args.file_a and args.file_b:
        pairs.append((args.label_a, args.file_a, args.label_b, args.file_b))
    if not pairs:
        parser.error("Provide --file-a/--file-b or --pairs")

    os.makedirs(args.output_dir, exist_ok=True)

    all_rows: List[Dict] = []
    for label_a, file_a, label_b, file_b in pairs:
        rows = compare_pair(
            file_a, file_b, label_a, label_b,
            n_resamples=args.n_resamples,
            seed=args.seed,
            retrieval_quality=retrieval_quality,
            min_retrieval_quality=args.min_retrieval_quality,
        )
        all_rows.extend(rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = write_csv(all_rows, args.output_dir, timestamp)
    txt_path = write_report(all_rows, args.output_dir, timestamp, args.n_resamples)
    print(f"Bootstrap CI CSV:    {csv_path}")
    print(f"Bootstrap CI report: {txt_path}")


if __name__ == "__main__":
    main()
