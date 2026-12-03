#!/usr/bin/env python3
"""
Negation-by-absence cross-extractor robustness — offline analysis.

Motivation
----------
The negation-by-absence operator emits refutation mass proportional to
`coverage × (1 − max_support)`, gated by the extractor LLM's estimate of
`absence_topical_mass`. The concern: under a weaker extractor (Gemma, Llama)
the coverage estimate degrades, so neg-abs may fire spuriously → false REJ.
The docstring of that operator flags "dangerous under sparse retrieval."

This script asks the empirical question directly: does REJ precision drop
on PubHealth when we switch from the deployed extractor to Gemma or Llama?

What it does
------------
For each available extractor's PubHealth Hybrid CSV:
  1. Count per-class prediction/gold counts.
  2. Compute per-class precision, recall, and F1 (CONF, REJ, NEI).
  3. Report the "false-REJ" rate — fraction of REJ predictions whose gold
     is not REJ — as the direct neg-abs-degradation signal.
  4. Compute a bootstrap 95% CI on REJ precision so cross-extractor gaps
     can be compared with uncertainty bounded.

If the weaker extractors show materially lower REJ precision, that confirms
the operator's docstring warning empirically. If they don't, the warning is
defused and can be moved to a limitations one-liner.

Usage
-----
    python neg_abs_cross_extractor.py --output neg_abs_report.txt
"""

from __future__ import annotations
import argparse
import csv
import glob
import os
import random
from collections import defaultdict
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


def _newest(pattern: str) -> Optional[str]:
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else None


def resolve_extractor_paths(results_root: str) -> Dict[str, Optional[str]]:
    """Return {extractor_name: path_to_hybrid_csv_on_pubhealth}."""
    dst_root = os.path.join(results_root, "graphical_GBF-DST")
    # Deployed = main extractor (whichever model was used for the freshcache run).
    deployed = _newest(os.path.join(
        dst_root,
        "deployed_topk_tau060_freshcache/pubhealth/K0_disc_on/"
        "kg_comparison_result_docs_hgbf_dst_hybrid_*.csv"))
    # Llama extractor: lamma_pubhealth_thr060_4axis
    lamma = _newest(os.path.join(
        dst_root, "lamma_pubhealth_thr060_4axis/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv"))
    if lamma is None:
        # fall back to the non-hybrid CSV if the hybrid variant is missing
        lamma = _newest(os.path.join(
            dst_root, "lamma_pubhealth_thr060_4axis/kg_comparison_result_docs_hgbf_dst_2*.csv"))
    # Gemma extractor: gemma_pubhealth_thr060_4axis
    gemma = _newest(os.path.join(
        dst_root, "gemma_pubhealth_thr060_4axis/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv"))
    if gemma is None:
        gemma = _newest(os.path.join(
            dst_root, "gemma_pubhealth_thr060_4axis/kg_comparison_result_docs_hgbf_dst_2*.csv"))
    return {"Deployed (main)": deployed,
            "Llama": lamma,
            "Gemma": gemma}


# ---------- metrics ----------

def per_class_prf(pairs: List[Tuple[str, str]],
                  cls: str) -> Tuple[float, float, float, int, int, int]:
    tp = sum(1 for p, g in pairs if p == cls and g == cls)
    fp = sum(1 for p, g in pairs if p == cls and g != cls)
    fn = sum(1 for p, g in pairs if p != cls and g == cls)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec  = tp / (tp + fn) if tp + fn else 0.0
    f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, tp, fp, fn


def rej_precision_bootstrap_ci(pairs: List[Tuple[str, str]],
                               n_boot: int = 500, seed: int = 42,
                               alpha: float = 0.05
                               ) -> Tuple[float, float, float]:
    """Bootstrap 95% CI on REJ precision."""
    rej_idx = [i for i, (p, _) in enumerate(pairs) if p == "REJ"]
    if not rej_idx:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    prec, _, _, _, _, _ = per_class_prf(pairs, "REJ")
    boots = []
    n = len(pairs)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sample = [pairs[i] for i in idx]
        s_prec, _, _, _, _, _ = per_class_prf(sample, "REJ")
        boots.append(s_prec)
    boots.sort()
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[int((1 - alpha / 2) * n_boot)]
    return prec, lo, hi


# ---------- main ----------

def analyze(results_root: str = ".", output: Optional[str] = None,
            n_boot: int = 500, seed: int = 42) -> None:
    lines: List[str] = []
    def W(s: str = ""):
        lines.append(s); print(s)

    W("=" * 100)
    W("NEGATION-BY-ABSENCE ROBUSTNESS — REJ precision cross-extractor on PubHealth")
    W("=" * 100)
    W("If negation-by-absence fires spuriously under weaker extractors, REJ")
    W("precision should drop materially as we move from the deployed extractor")
    W("to Gemma or Llama. Uses the hybrid CSV in each extractor's PubHealth run.")
    W("")

    paths = resolve_extractor_paths(results_root)
    W(f"  {'Extractor':<20} {'n':>5} {'REJ prec':>10} {'95% CI':>18}  "
      f"{'REJ rec':>8} {'REJ F1':>8}   {'CONF prec':>10} {'NEI prec':>10}")

    results: Dict[str, dict] = {}
    for extractor, path in paths.items():
        if not path or not os.path.exists(path):
            W(f"  {extractor:<20}  (not found: {path})")
            continue
        pairs = []
        for r in csv.DictReader(open(path)):
            g = norm(r.get("human_verdict", ""))
            p = norm(r.get("with_kg_verdict", ""))
            if g in ("CONF", "REJ", "NEI"):
                pairs.append((p, g))
        n = len(pairs)
        rej_prec, rej_lo, rej_hi = rej_precision_bootstrap_ci(
            pairs, n_boot=n_boot, seed=seed)
        _, rej_rec, rej_f1, _, _, _ = per_class_prf(pairs, "REJ")
        conf_prec, _, _, _, _, _ = per_class_prf(pairs, "CONF")
        nei_prec,  _, _, _, _, _ = per_class_prf(pairs, "NEI")
        W(f"  {extractor:<20} {n:>5d} {100*rej_prec:>9.2f}% "
          f"[{100*rej_lo:>5.1f}, {100*rej_hi:>5.1f}]  "
          f"{100*rej_rec:>7.2f}% {100*rej_f1:>7.2f}%   "
          f"{100*conf_prec:>9.2f}% {100*nei_prec:>9.2f}%")
        results[extractor] = {
            "n": n, "rej_prec": rej_prec,
            "rej_ci": (rej_lo, rej_hi),
            "rej_rec": rej_rec, "rej_f1": rej_f1,
        }

    W("")
    W("Interpretation:")
    W("  Compare REJ precision across rows. If Gemma/Llama fall materially")
    W("  below the deployed extractor (CI-non-overlapping), the negation-by-")
    W("  absence operator's coverage-estimate warning is empirically confirmed.")
    W("  If CIs overlap, the warning is a design-time hedge with no test-time")
    W("  manifestation on PubHealth.")

    if "Deployed (main)" in results and "Gemma" in results:
        d = results["Deployed (main)"]; g = results["Gemma"]
        gap = d["rej_prec"] - g["rej_prec"]
        overlap = not (d["rej_ci"][0] > g["rej_ci"][1] or
                       g["rej_ci"][0] > d["rej_ci"][1])
        W(f"")
        W(f"  Deployed vs Gemma REJ-precision gap = "
          f"{100*gap:+.2f} pp   CIs {'overlap' if overlap else 'DISJOINT'}")
    if "Deployed (main)" in results and "Llama" in results:
        d = results["Deployed (main)"]; l = results["Llama"]
        gap = d["rej_prec"] - l["rej_prec"]
        overlap = not (d["rej_ci"][0] > l["rej_ci"][1] or
                       l["rej_ci"][0] > d["rej_ci"][1])
        W(f"  Deployed vs Llama REJ-precision gap = "
          f"{100*gap:+.2f} pp   CIs {'overlap' if overlap else 'DISJOINT'}")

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
    analyze(results_root=args.results_root, output=args.output,
            n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
