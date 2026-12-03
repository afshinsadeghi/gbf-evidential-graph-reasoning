#!/usr/bin/env python3
"""
Recompute Yager's pre-redistribution conflict mass K per claim, offline.

Motivation
----------
A reviewer critique flagged "K = 0 for every single claim in the deployed
CSVs" as evidence that the H-GBF-DST fusion is conflict-blind. That
observation is real about the CSV column, but it is a *serialization*
artifact:

    yager()  in  graphical_GBF-DST/hgbf_dst.py  computes K locally
    (K = 1 - s_C - s_R + s_th) and folds it into m(Theta), returning
    only {"m_C", "m_R", "m_theta"}. The pipeline writer
    (run_hgbf_dst.py:452) then does mass.get("K", 0.0), which defaults
    to 0.0 because "K" is not in the returned dict. Hence every row in
    hgbf_masses_*.csv reports K = 0.0000 — a hardcoded default, not a
    measurement.

Structurally, Yager's rule *is* defined to reassign the pre-redistribution
conflict K to m(Theta). That design consequence — the deployed system
cannot distinguish "no evidence" from "contradictory evidence" using K
alone — is real and worth reporting. But the empirical statement should
be based on the recomputed K, not on a serialization default.

What this script does
---------------------
1. Loads cached scored_triples_<mode>_4axis.csv (offline, no LLM calls).
2. Builds the L2 BBA per triple (same construction as the paper).
3. Fuses all triples per claim with Yager and records the *actual* K.
4. Reports:
     - K distribution over claims (mean, max, quantiles, zero-count).
     - K on "genuine-conflict" claims (>=2 positive-score + >=2 negative-score triples).
     - Verdict breakdown on those claims (fraction resolving to NEI).
     - A cross-check that the CSV's K column is uniformly 0.0 (serialization bug).

Usage
-----
    python compute_yager_conflict_k.py --output yager_k_report.txt

All paths are relative to the repo root; run from the kg_rag_llm_validation
top level (or pass --results-root).
"""

from __future__ import annotations
import argparse
import csv
import glob
import os
import statistics
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

csv.field_size_limit(10 ** 7)


# ------------------------------- BBA / Yager -------------------------------

def bba(E: float, W: float = 1.0) -> Tuple[float, float, float]:
    """L2 BBA per triple: m(C)=((max(E,0)/2)^2)*W, m(R)=((max(-E,0)/2)^2)*W."""
    mC = ((max(E, 0.0) / 2.0) ** 2) * W
    mR = ((max(-E, 0.0) / 2.0) ** 2) * W
    return mC, mR, 1.0 - mC - mR


def yager_with_K(bbas: List[Tuple[float, float, float]]
                 ) -> Tuple[float, float, float, float]:
    """Yager combination that also returns the pre-redistribution conflict K.

    Matches hgbf_dst.py::yager exactly, but exposes K instead of folding it.
    Returns (m_C, m_R, m_theta_ignorance_only, K), where the reported
    m_theta_ignorance_only is s_th (i.e. without K added), so the caller
    can inspect the split between structural ignorance and reassigned conflict.
    """
    if not bbas:
        return 0.0, 0.0, 1.0, 0.0
    s_C = s_R = s_th = 1.0
    for mC, mR, mTh in bbas:
        s_C  *= (mC + mTh)
        s_R  *= (mR + mTh)
        s_th *= mTh
    m_C = max(0.0, s_C - s_th)
    m_R = max(0.0, s_R - s_th)
    K = max(0.0, 1.0 - s_C - s_R + s_th)   # pre-redistribution conflict
    return m_C, m_R, s_th, K


def argmax_verdict(mC: float, mR: float, mTh_plus_K: float) -> str:
    scores = {"CONF": mC, "REJ": mR, "NEI": mTh_plus_K}
    return max(scores, key=scores.get)


# ------------------------------- helpers -------------------------------

def _quantile(xs: List[float], q: float) -> float:
    if not xs: return 0.0
    ys = sorted(xs)
    i = int(q * (len(ys) - 1))
    return ys[i]


def norm_verdict(v: str) -> str:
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


# ------------------------------- main analysis -------------------------------

MODES = ["gold", "answer", "docs", "pubhealth"]


def resolve_paths(results_root: str) -> Dict[str, Dict[str, Optional[str]]]:
    """Return {mode: {'triples': ..., 'masses_csv': ..., 'hybrid_csv': ...}}."""
    out: Dict[str, Dict[str, Optional[str]]] = {}
    triples_root = os.path.join(results_root, "scores_averitec_thr060")
    dst_root = os.path.join(results_root,
                            "graphical_GBF-DST/deployed_topk_tau060_freshcache")
    triples_paths = {
        "gold":      f"{triples_root}/gold/scored_triples_gold_4axis.csv",
        "answer":    f"{triples_root}/answer/scored_triples_answer_4axis.csv",
        "docs":      f"{triples_root}/docs/scored_triples_docs_4axis.csv",
        "pubhealth": f"{triples_root}/pubhealth/scored_triples_pubhealth_4axis.csv",
    }
    masses_paths = {
        "gold":      f"{dst_root}/gold/K1_disc_on/hgbf_masses_gold_20260727_105454.csv",
        "answer":    f"{dst_root}/answer/K0_disc_on/hgbf_masses_answer_20260727_130330.csv",
        "docs":      _newest(f"{dst_root}/docs/K4_disc_on/hgbf_masses_docs_*.csv"),
        "pubhealth": _newest(f"{dst_root}/pubhealth/K0_disc_on/hgbf_masses_docs_*.csv"),
    }
    for m in MODES:
        out[m] = {
            "triples": triples_paths.get(m),
            "masses_csv": masses_paths.get(m),
        }
    return out


def analyze(results_root: str = ".", output: Optional[str] = None) -> None:
    lines: List[str] = []
    def W(s: str = ""):
        lines.append(s); print(s)

    W("=" * 100)
    W("YAGER CONFLICT K — recomputed offline from cached scored triples")
    W("=" * 100)
    W("")
    W("Context: the K column in hgbf_masses_*.csv is a hardcoded 0.0 because")
    W("hgbf_dst.py::yager() folds K into m(Θ) and does not expose it in its")
    W("return dict; the CSV writer's mass.get('K', 0.0) then defaults. We")
    W("recompute K here as K = 1 - s_C - s_R + s_th from the per-triple L2 BBAs.")
    W("")

    paths = resolve_paths(results_root)

    for mode in MODES:
        triples_path = paths[mode]["triples"]
        masses_path  = paths[mode]["masses_csv"]

        W(f"=== {mode.upper()} ===")
        if not triples_path or not os.path.exists(triples_path):
            W(f"  triples not found: {triples_path}"); W(""); continue

        # (a) cross-check the deployed CSV's K column, if available
        csv_K_stats = None
        if masses_path and os.path.exists(masses_path):
            ks_csv = []
            for r in csv.DictReader(open(masses_path)):
                try: ks_csv.append(float(r.get("K", 0.0) or 0.0))
                except Exception: pass
            csv_K_stats = {
                "n": len(ks_csv),
                "zero_frac": (sum(1 for k in ks_csv if k == 0.0) / max(len(ks_csv), 1)),
                "mean": (sum(ks_csv) / len(ks_csv)) if ks_csv else 0.0,
                "max":  max(ks_csv) if ks_csv else 0.0,
            }
            W(f"  Deployed CSV K column (serialization bug — hardcoded default):")
            W(f"    n={csv_K_stats['n']}   zero-fraction={csv_K_stats['zero_frac']*100:.1f}%"
              f"   mean={csv_K_stats['mean']:.6f}   max={csv_K_stats['max']:.6f}")

        # (b) recompute K from cached triples using flat Yager
        E_by_claim: Dict[str, List[float]] = defaultdict(list)
        for r in csv.DictReader(open(triples_path)):
            cid = r["claim_id"].strip()
            try: sc = float(r.get("score", 0) or 0)
            except Exception: sc = 0.0
            E_by_claim[cid].append(sc)

        Ks: List[float] = []
        Ks_by_verdict: Dict[str, List[float]] = defaultdict(list)
        conflict_claims: List[Tuple[str, float, str]] = []  # (cid, K, verdict)
        n_conflict_by_verdict = defaultdict(int)

        n_claims = 0
        for cid, Es in E_by_claim.items():
            if not Es:
                continue
            n_claims += 1
            bbas = [bba(e) for e in Es]
            m_C, m_R, m_th_only, K = yager_with_K(bbas)
            # Yager output: m(Θ) receives K (structural + reassigned conflict)
            m_th_out = m_th_only + K
            verdict = argmax_verdict(m_C, m_R, m_th_out)
            Ks.append(K)
            Ks_by_verdict[verdict].append(K)

            # "genuine conflict" per LLM2's operationalisation:
            #   >= 2 positive-score triples AND >= 2 negative-score triples
            n_pos = sum(1 for e in Es if e > 0)
            n_neg = sum(1 for e in Es if e < 0)
            if n_pos >= 2 and n_neg >= 2:
                conflict_claims.append((cid, K, verdict))
                n_conflict_by_verdict[verdict] += 1

        W(f"  Recomputed pre-redistribution K over {n_claims} claims:")
        W(f"    mean={statistics.fmean(Ks):.4f}"
          f"   median={_quantile(Ks, 0.5):.4f}"
          f"   p90={_quantile(Ks, 0.9):.4f}"
          f"   max={max(Ks):.4f}"
          f"   zero-fraction={sum(1 for k in Ks if k == 0.0)/n_claims*100:.1f}%")

        for v in ("CONF", "REJ", "NEI"):
            ks = Ks_by_verdict.get(v, [])
            if ks:
                W(f"    {v:<4}  n={len(ks):5d}  K_mean={statistics.fmean(ks):.4f}"
                  f"   K_p90={_quantile(ks, 0.9):.4f}")

        # Report the conflict-subset behavior LLM2 highlighted
        if conflict_claims:
            Ks_conf = [k for _, k, _ in conflict_claims]
            n = len(conflict_claims)
            W(f"  \"Genuine conflict\" subset (>=2 pos-E AND >=2 neg-E triples): n={n}")
            W(f"    K_mean={statistics.fmean(Ks_conf):.4f}"
              f"   K_p50={_quantile(Ks_conf, 0.5):.4f}"
              f"   K_p90={_quantile(Ks_conf, 0.9):.4f}"
              f"   K_max={max(Ks_conf):.4f}")
            for v in ("CONF", "REJ", "NEI"):
                if n_conflict_by_verdict[v]:
                    W(f"      → resolves to {v}: {n_conflict_by_verdict[v]}"
                      f" ({100*n_conflict_by_verdict[v]/n:.1f}%)")
        else:
            W("  No claims match the >=2 pos AND >=2 neg conflict subset.")

        W("")

    W("Takeaways for the Limitations paragraph:")
    W("  1. The 'K=0 across all claims' observation in the deployed CSV is a")
    W("     serialization default (hgbf_dst.py::yager does not expose K),")
    W("     not a measurement of the fusion's behavior.")
    W("  2. The *actual* pre-redistribution K is non-zero — see per-mode")
    W("     distributions above — but by Yager's construction it is folded")
    W("     into m(Θ), so the deployed decoder cannot distinguish conflict")
    W("     from ignorance without an additional channel.")
    W("  3. That additional channel is exactly the Smets TBM m(∅) diagnostic")
    W("     reported in the paper (Section on m(∅)); the honest scope is that")
    W("     it produces a CI-significant separation only on PubHealth.")

    if output:
        with open(output, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nWrote report to {output}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results-root", type=str, default="results",
                   help="Root directory containing scores_averitec_thr060/ and "
                        "graphical_GBF-DST/. Default: 'results' (repo layout).")
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()
    analyze(results_root=args.results_root, output=args.output)


if __name__ == "__main__":
    main()
