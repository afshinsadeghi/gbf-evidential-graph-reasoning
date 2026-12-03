#!/usr/bin/env python3
"""
Cost-sensitive decoder — dev/test split with SAME-SAMPLE Vanilla comparison.

Motivation
----------
An earlier version of this analysis compared CS-Hybrid numbers on the test
half (n≈440 on Docs, n≈558 on PubHealth) against Vanilla-LLM numbers from
Table 1 (full benchmark, n=1041, n=1166). LLM1 correctly flagged that as
invalid — different claim sets, ~1-point margins. This script fixes that by
also computing Vanilla-LLM Acc/mF1 on the EXACT same test-half claim IDs
using the `without_kg_verdict` column of the hybrid CSVs, so the reader
sees like-for-like Δs vs both the argmax-Hybrid baseline and Vanilla-LLM.

We also honestly report the mechanism at the dev-selected α: the fraction
of test-set verdicts that come from the fusion vs the Vanilla-LLM fallback.
Where 76-85% come from Vanilla, this is a *learned deferral gate* on the
belief masses, not a fusion improvement. That framing belongs with an
ablation table, not a main-results claim.

Usage
-----
    python cost_sensitive_devtest_v2.py --n-boot 500 --seed 42 \
        --output cost_sensitive_devtest_v2_report.txt
"""

from __future__ import annotations
import argparse
import csv
import glob
import random
from typing import Dict, List, Optional, Tuple

csv.field_size_limit(10 ** 7)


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


def paired_boot_ci(new_pairs, base_pairs, stat="acc",
                   n_boot=500, alpha=0.05,
                   rng: Optional[random.Random] = None):
    """Paired bootstrap on matched claim indices."""
    if rng is None: rng = random.Random(42)
    n = len(new_pairs)
    def _stat(pairs):
        if stat == "acc":
            return 100 * sum(1 for p, g in pairs if p == g) / len(pairs)
        return 100 * macro_f1(pairs)
    point = _stat(new_pairs) - _stat(base_pairs)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        newb = [new_pairs[i] for i in idx]
        baseb = [base_pairs[i] for i in idx]
        boots.append(_stat(newb) - _stat(baseb))
    boots.sort()
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[int((1 - alpha / 2) * n_boot)]
    return point, lo, hi


def _newest(p):
    m = sorted(glob.glob(p))
    if not m: raise FileNotFoundError(p)
    return m[-1]


def resolve_files(results_root="results"):
    root = f"{results_root}/graphical_GBF-DST/deployed_topk_tau060_freshcache"
    return {
        "gold":      (f"{root}/gold/K1_disc_on/hgbf_masses_gold_20260727_105454.csv",
                      f"{root}/gold/K1_disc_on/kg_comparison_result_gold_hgbf_dst_hybrid_20260727_105454.csv"),
        "answer":    (f"{root}/answer/K0_disc_on/hgbf_masses_answer_20260727_130330.csv",
                      f"{root}/answer/K0_disc_on/kg_comparison_result_answer_hgbf_dst_hybrid_20260727_130330.csv"),
        "docs":      (_newest(f"{root}/docs/K4_disc_on/hgbf_masses_docs_*.csv"),
                      _newest(f"{root}/docs/K4_disc_on/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv")),
        "pubhealth": (_newest(f"{root}/pubhealth/K0_disc_on/hgbf_masses_docs_*.csv"),
                      _newest(f"{root}/pubhealth/K0_disc_on/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv")),
    }


ALPHA_GRID = [0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]


def cs_hybrid_verdict(mC, mR, mTh, alpha, vanilla_verdict):
    scores = {"CONF": mC, "REJ": mR, "NEI": alpha * mTh}
    pred = max(scores, key=scores.get)
    return (vanilla_verdict, "vanilla") if pred == "NEI" else (pred, "fusion")


def analyze(results_root="results", n_boot=500, seed=42,
            output: Optional[str] = None):
    lines: List[str] = []
    def W(s: str = ""):
        lines.append(s); print(s)

    W("=" * 110)
    W(f"COST-SENSITIVE Hybrid-CS — dev/test split + SAME-SAMPLE Vanilla comparison   "
      f"(n_boot={n_boot}, seed={seed})")
    W("=" * 110)
    W("Split: 50/50 by claim_id (shuffled with fixed seed).")
    W("Baselines evaluated on the same test-half IDs so all deltas are like-for-like:")
    W("  • argmax-Hybrid    — with_kg_verdict from hybrid CSV (deployed decoder).")
    W("  • Vanilla-LLM      — without_kg_verdict from hybrid CSV (same claims).")
    W("Test-set columns therefore compare identical claim samples across all rows.")
    W("")

    for mode, (mass_path, hyb_path) in resolve_files(results_root).items():
        # Load masses + hybrid rows
        masses = {}
        with open(mass_path) as f:
            for r in csv.DictReader(f):
                masses[r["claim_id"].strip()] = (
                    float(r["m_C"]), float(r["m_R"]), float(r["m_theta"]))
        rows = list(csv.DictReader(open(hyb_path)))
        rows = [r for r in rows if r.get("human_verdict") and
                r["claim_id"].strip() in masses]

        # 50/50 split by shuffled index
        rng = random.Random(seed)
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        cut = len(idx) // 2
        dev_rows  = [rows[i] for i in idx[:cut]]
        test_rows = [rows[i] for i in idx[cut:]]

        def build_pairs(subset_rows, alpha):
            pairs = []
            sources = {"fusion": 0, "vanilla": 0}
            for r in subset_rows:
                cid = r["claim_id"].strip()
                mC, mR, mTh = masses[cid]
                v = norm(r["without_kg_verdict"])
                pred, source = cs_hybrid_verdict(mC, mR, mTh, alpha, v)
                pairs.append((pred, norm(r["human_verdict"])))
                sources[source] += 1
            return pairs, sources

        # Baseline argmax-Hybrid and Vanilla-LLM pairs on both halves
        base_hyb_dev = [(norm(r["with_kg_verdict"]), norm(r["human_verdict"]))
                        for r in dev_rows]
        base_hyb_test = [(norm(r["with_kg_verdict"]), norm(r["human_verdict"]))
                         for r in test_rows]
        vanilla_test = [(norm(r["without_kg_verdict"]), norm(r["human_verdict"]))
                        for r in test_rows]

        # Sweep α on dev by mF1
        best_alpha = 1.0
        best_dev_mf1 = 100 * macro_f1(base_hyb_dev)
        for a in ALPHA_GRID:
            pairs, _ = build_pairs(dev_rows, a)
            m = 100 * macro_f1(pairs)
            if m > best_dev_mf1:
                best_dev_mf1 = m
                best_alpha = a

        # Evaluate on test at α*
        test_pairs, test_sources = build_pairs(test_rows, best_alpha)

        # Test-half absolute point stats
        def _acc(ps): return 100 * sum(1 for p, g in ps if p == g) / len(ps)
        def _mf1(ps): return 100 * macro_f1(ps)
        cs_acc, cs_mf1 = _acc(test_pairs), _mf1(test_pairs)
        hb_acc, hb_mf1 = _acc(base_hyb_test), _mf1(base_hyb_test)
        vn_acc, vn_mf1 = _acc(vanilla_test), _mf1(vanilla_test)

        # Paired-bootstrap CIs for CS-Hybrid vs argmax-Hybrid
        d_hb_acc, d_hb_acc_lo, d_hb_acc_hi = paired_boot_ci(
            test_pairs, base_hyb_test, "acc",
            n_boot=n_boot, rng=random.Random(seed + 1))
        d_hb_mf1, d_hb_mf1_lo, d_hb_mf1_hi = paired_boot_ci(
            test_pairs, base_hyb_test, "mf1",
            n_boot=n_boot, rng=random.Random(seed + 2))

        # Paired-bootstrap CIs for CS-Hybrid vs Vanilla-LLM
        d_vn_acc, d_vn_acc_lo, d_vn_acc_hi = paired_boot_ci(
            test_pairs, vanilla_test, "acc",
            n_boot=n_boot, rng=random.Random(seed + 3))
        d_vn_mf1, d_vn_mf1_lo, d_vn_mf1_hi = paired_boot_ci(
            test_pairs, vanilla_test, "mf1",
            n_boot=n_boot, rng=random.Random(seed + 4))

        # Vanilla vs argmax-Hybrid (context — the standing baseline gap)
        d_vh_acc, d_vh_acc_lo, d_vh_acc_hi = paired_boot_ci(
            base_hyb_test, vanilla_test, "acc",
            n_boot=n_boot, rng=random.Random(seed + 5))
        d_vh_mf1, d_vh_mf1_lo, d_vh_mf1_hi = paired_boot_ci(
            base_hyb_test, vanilla_test, "mf1",
            n_boot=n_boot, rng=random.Random(seed + 6))

        n_fusion = test_sources["fusion"]
        n_vanilla = test_sources["vanilla"]
        n_test = len(test_pairs)
        pct_fusion = 100 * n_fusion / n_test

        def sig(lo, hi): return "*" if not (lo <= 0 <= hi) else " "

        W(f"=== {mode.upper()}   (dev n={len(dev_rows)},  test n={n_test},  α*={best_alpha}) ===")
        W(f"  Absolute test-half numbers (same claim IDs across all three):")
        W(f"    argmax-Hybrid   Acc = {hb_acc:6.2f}   mF1 = {hb_mf1:6.2f}")
        W(f"    Vanilla-LLM     Acc = {vn_acc:6.2f}   mF1 = {vn_mf1:6.2f}")
        W(f"    CS-Hybrid @ α*  Acc = {cs_acc:6.2f}   mF1 = {cs_mf1:6.2f}")
        W(f"  Paired ΔCS-vs-Hybrid  Acc = {d_hb_acc:+.2f} [{d_hb_acc_lo:+.2f}, {d_hb_acc_hi:+.2f}]{sig(d_hb_acc_lo,d_hb_acc_hi)}"
          f"   mF1 = {d_hb_mf1:+.2f} [{d_hb_mf1_lo:+.2f}, {d_hb_mf1_hi:+.2f}]{sig(d_hb_mf1_lo,d_hb_mf1_hi)}")
        W(f"  Paired ΔCS-vs-Vanilla Acc = {d_vn_acc:+.2f} [{d_vn_acc_lo:+.2f}, {d_vn_acc_hi:+.2f}]{sig(d_vn_acc_lo,d_vn_acc_hi)}"
          f"   mF1 = {d_vn_mf1:+.2f} [{d_vn_mf1_lo:+.2f}, {d_vn_mf1_hi:+.2f}]{sig(d_vn_mf1_lo,d_vn_mf1_hi)}")
        W(f"  Paired ΔHybrid-vs-Van Acc = {d_vh_acc:+.2f} [{d_vh_acc_lo:+.2f}, {d_vh_acc_hi:+.2f}]{sig(d_vh_acc_lo,d_vh_acc_hi)}"
          f"   mF1 = {d_vh_mf1:+.2f} [{d_vh_mf1_lo:+.2f}, {d_vh_mf1_hi:+.2f}]{sig(d_vh_mf1_lo,d_vh_mf1_hi)}   (context — the standing gap)")
        W(f"  Mechanism at α*: {n_fusion}/{n_test} ({pct_fusion:.1f}%) verdicts from fusion, "
          f"{n_vanilla}/{n_test} ({100-pct_fusion:.1f}%) from Vanilla fallback")
        W(f"    * = 95% paired-bootstrap CI excludes zero")
        W("")

    W("Reading:")
    W("  The Δ CS-vs-Vanilla row is the only fair 'beats Vanilla' claim, since it")
    W("  compares identical claim sets. It should be read alongside the Vanilla-")
    W("  fallback fraction: if fallback >= 70% and Δ CS-vs-Vanilla ~ 0, the CS")
    W("  decoder is a learned deferral gate to Vanilla, not a fusion win.")
    if output:
        with open(output, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nWrote report to {output}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results-root", type=str, default="results")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()
    analyze(results_root=args.results_root, n_boot=args.n_boot,
            seed=args.seed, output=args.output)


if __name__ == "__main__":
    main()
