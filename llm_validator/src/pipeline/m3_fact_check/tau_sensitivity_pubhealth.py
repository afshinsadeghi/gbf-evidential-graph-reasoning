#!/usr/bin/env python3
"""
τ-sensitivity of the H-GBF-DST decoder on PubHealth (and, by request,
on any AVeriTeC mode) — computed offline from cached scored triples.

Motivation
----------
A reviewer critique flagged that the paper's evidence-strength threshold τ
(the score cutoff below which a scored triple is effectively treated as
"no evidence") is calibrated on AVeriTeC dev and reused on PubHealth,
whose class balance and evidence style differ. Rather than hedge with a
one-line limitation, we bound the concern with a τ-sensitivity curve.

Procedure
---------
The paper's per-triple score E is quantised to integers {-2, -1, 0, +1, +2},
so a |score| cutoff in (0, 1) filters exactly the same set as |score| >= 0.
The reviewer's τ-transfer concern is therefore evaluated on the finer-grained
`strength` axis (continuous, [0, 1]), which is the LLM's confidence in the
polarity call and the natural knob for "evidence must be at least this strong
to count." We also report the coarse |score| sweep for completeness.

For each τ:
  1. Load cached scored_triples_<mode>_4axis.csv (offline; no LLM calls).
  2. Filter triples by strength >= τ (or |score| >= τ, for the coarse sweep).
  3. Build the L2 BBA per triple (identical to the paper's construction).
  4. Fuse per claim with the Yager root rule.
  5. Decode by argmax over root masses; report Acc, mF1, commit%, and
     committed-only Acc/mF1.

Also reports where the current deployed default τ = 0.60 sits on the curve
and the argmax τ per benchmark on both mF1 and committed mF1.

Usage
-----
  python tau_sensitivity_pubhealth.py --output tau_sensitivity.txt
  # sweep other benchmarks too:
  python tau_sensitivity_pubhealth.py --modes pubhealth,docs --output tau.txt
"""

from __future__ import annotations
import argparse
import csv
import glob
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

csv.field_size_limit(10 ** 7)


# ---------- BBA + Yager (matches hgbf_dst.py exactly) ----------

def bba(E: float, W: float = 1.0) -> Tuple[float, float, float]:
    mC = ((max(E, 0.0) / 2.0) ** 2) * W
    mR = ((max(-E, 0.0) / 2.0) ** 2) * W
    return mC, mR, 1.0 - mC - mR


def yager(bbas: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    if not bbas: return 0.0, 0.0, 1.0
    s_C = s_R = s_th = 1.0
    for mC, mR, mTh in bbas:
        s_C  *= (mC + mTh)
        s_R  *= (mR + mTh)
        s_th *= mTh
    K = max(0.0, 1.0 - s_C - s_R + s_th)
    m_C = max(0.0, s_C - s_th)
    m_R = max(0.0, s_R - s_th)
    m_Th = s_th + K   # Yager: conflict absorbed into m(Θ)
    return m_C, m_R, m_Th


def argmax_verdict(mC: float, mR: float, mTh: float) -> str:
    scores = {"CONF": mC, "REJ": mR, "NEI": mTh}
    return max(scores, key=scores.get)


# ---------- helpers ----------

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
        rec = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)
    return sum(f1s) / len(f1s)


def acc_and_mf1(pairs):
    if not pairs: return 0.0, 0.0
    acc = 100 * sum(1 for p, g in pairs if p == g) / len(pairs)
    mf1 = 100 * macro_f1(pairs)
    return acc, mf1


def _newest(pat):
    m = sorted(glob.glob(pat))
    return m[-1] if m else None


# ---------- data source paths ----------

def resolve(results_root: str, mode: str) -> Tuple[Optional[str], Optional[str]]:
    triples_root = os.path.join(results_root, "scores_averitec_thr060")
    dst_root = os.path.join(results_root,
                            "graphical_GBF-DST/deployed_topk_tau060_freshcache")
    triples = {
        "gold":      f"{triples_root}/gold/scored_triples_gold_4axis.csv",
        "answer":    f"{triples_root}/answer/scored_triples_answer_4axis.csv",
        "docs":      f"{triples_root}/docs/scored_triples_docs_4axis.csv",
        "pubhealth": f"{triples_root}/pubhealth/scored_triples_pubhealth_4axis.csv",
    }
    # We only need human_verdict from the label source; the hybrid CSV
    # happens to be the lightest source of that column per claim.
    label = {
        "gold":      f"{dst_root}/gold/K1_disc_on/kg_comparison_result_gold_hgbf_dst_hybrid_20260727_105454.csv",
        "answer":    f"{dst_root}/answer/K0_disc_on/kg_comparison_result_answer_hgbf_dst_hybrid_20260727_130330.csv",
        "docs":      _newest(f"{dst_root}/docs/K4_disc_on/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv"),
        "pubhealth": _newest(f"{dst_root}/pubhealth/K0_disc_on/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv"),
    }
    return triples.get(mode), label.get(mode)


# ---------- main sweep ----------

TAU_GRID = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]


def sweep_mode(mode: str, results_root: str,
               W_write) -> Optional[Dict[str, float]]:
    triples_path, label_path = resolve(results_root, mode)
    if not (triples_path and os.path.exists(triples_path)):
        W_write(f"  triples not found: {triples_path}"); return None
    if not (label_path and os.path.exists(label_path)):
        W_write(f"  labels not found: {label_path}"); return None

    # human labels per claim
    human: Dict[str, str] = {}
    for r in csv.DictReader(open(label_path)):
        cid = r["claim_id"].strip()
        g = norm(r.get("human_verdict", ""))
        if g in ("CONF", "REJ", "NEI"):
            human[cid] = g

    # per-triple (E, strength) per claim
    ES_by_claim: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    with open(triples_path) as f:
        for r in csv.DictReader(f):
            cid = r["claim_id"].strip()
            try: e = float(r.get("score", 0) or 0)
            except Exception: e = 0.0
            try: s = float(r.get("strength", 0) or 0)
            except Exception: s = 0.0
            ES_by_claim[cid].append((e, s))

    W_write(f"  Sweep on the continuous `strength` axis (LLM confidence in polarity call):")
    W_write(f"    filter = keep triples with strength >= τ, then Yager fusion.")
    W_write(f"  {'τ':>5} {'n':>5} {'commit%':>8} {'Acc':>7} {'mF1':>7} "
            f"{'Acc-commit':>11} {'mF1-commit':>11}")

    curve: Dict[float, Tuple[float, float, float]] = {}
    best_mf1 = (None, -1.0); best_mf1_c = (None, -1.0)
    default_60 = None

    for tau in TAU_GRID:
        pairs_all: List[Tuple[str, str]] = []
        pairs_commit: List[Tuple[str, str]] = []
        n_commit = 0
        for cid, g in human.items():
            ES = ES_by_claim.get(cid, [])
            Es_f = [e for (e, s) in ES if s >= tau]
            if not Es_f:
                pred = "NEI"
                mC = mR = 0.0; mTh = 1.0
            else:
                bbas = [bba(e) for e in Es_f]
                mC, mR, mTh = yager(bbas)
                pred = argmax_verdict(mC, mR, mTh)
            pairs_all.append((pred, g))
            if pred in ("CONF", "REJ"):
                n_commit += 1
                pairs_commit.append((pred, g))
        n = len(pairs_all)
        commit_pct = 100 * n_commit / max(n, 1)
        acc, mf1 = acc_and_mf1(pairs_all)
        acc_c, mf1_c = acc_and_mf1(pairs_commit)
        curve[tau] = (acc, mf1, commit_pct)
        marker = " *" if tau == 0.60 else "  "
        W_write(f"  {tau:>5.2f} {n:>5d} {commit_pct:>7.1f}% "
                f"{acc:>7.2f} {mf1:>7.2f} {acc_c:>11.2f} {mf1_c:>11.2f}{marker}")
        if mf1 > best_mf1[1]:  best_mf1 = (tau, mf1)
        if mf1_c > best_mf1_c[1]: best_mf1_c = (tau, mf1_c)
        if tau == 0.60: default_60 = (acc, mf1, commit_pct, acc_c, mf1_c)

    # ---- Coarse |score| sweep (integer grid) — completeness check ----
    W_write("")
    W_write(f"  Coarse |score| sweep (integer grid, LLM polarity magnitude ∈ {{0,1,2}}):")
    W_write(f"  {'τ':>5} {'n':>5} {'commit%':>8} {'Acc':>7} {'mF1':>7} "
            f"{'Acc-commit':>11} {'mF1-commit':>11}")
    for tau_i in [0.0, 1.0, 2.0]:
        pairs_all = []; pairs_commit = []; n_commit = 0
        for cid, g in human.items():
            ES = ES_by_claim.get(cid, [])
            Es_f = [e for (e, s) in ES if abs(e) >= tau_i]
            if not Es_f:
                pred = "NEI"
            else:
                bbas = [bba(e) for e in Es_f]
                mC, mR, mTh = yager(bbas)
                pred = argmax_verdict(mC, mR, mTh)
            pairs_all.append((pred, g))
            if pred in ("CONF", "REJ"):
                n_commit += 1; pairs_commit.append((pred, g))
        n = len(pairs_all)
        commit_pct = 100 * n_commit / max(n, 1)
        acc, mf1 = acc_and_mf1(pairs_all)
        acc_c, mf1_c = acc_and_mf1(pairs_commit)
        W_write(f"  {tau_i:>5.2f} {n:>5d} {commit_pct:>7.1f}% "
                f"{acc:>7.2f} {mf1:>7.2f} {acc_c:>11.2f} {mf1_c:>11.2f}")

    W_write(f"    * = deployed default τ = 0.60")
    W_write(f"    argmax mF1  τ = {best_mf1[0]:.2f}   (mF1 = {best_mf1[1]:.2f})")
    W_write(f"    argmax commit-mF1  τ = {best_mf1_c[0]:.2f}   (mF1_c = {best_mf1_c[1]:.2f})")
    if default_60:
        acc, mf1, cp, acc_c, mf1_c = default_60
        gap_mf1 = best_mf1[1] - mf1
        W_write(f"    at deployed τ=0.60: Acc={acc:.2f}, mF1={mf1:.2f}, commit%={cp:.1f}")
        W_write(f"    gap vs best-mF1 τ: ΔmF1 = {gap_mf1:+.2f}")
    return {"default_mf1": default_60[1] if default_60 else 0.0,
            "best_mf1": best_mf1[1], "best_mf1_tau": best_mf1[0]}


def analyze(modes: List[str], results_root: str = ".",
            output: Optional[str] = None) -> None:
    lines: List[str] = []
    def W(s: str = ""):
        lines.append(s); print(s)

    W("=" * 100)
    W("τ-SENSITIVITY — sweeping the per-triple evidence-strength threshold")
    W("=" * 100)
    W("Rule: keep only scored triples with |score| >= τ before Yager fusion.")
    W("      τ = 0.00 uses every triple. τ = 0.60 is the deployed default.")
    W("      Larger τ → more selective → higher NEI rate + higher per-commit precision.")
    W("      commit% = fraction of claims where root argmax lands on CONF or REJ.")
    W("      Acc-commit / mF1-commit = Acc / mF1 conditional on committing.")
    W("")

    for mode in modes:
        W(f"=== {mode.upper()} ===")
        sweep_mode(mode, results_root, W)
        W("")

    W("Reading the curve:")
    W("  If mF1 is flat over a wide τ range, the deployed decoder is robust")
    W("  to τ transfer; if not, the τ chosen on AVeriTeC dev underperforms")
    W("  on PubHealth and the paper should either (a) tune τ per benchmark")
    W("  or (b) report the per-benchmark best-τ mF1 as a robustness bound.")

    if output:
        with open(output, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nWrote report to {output}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results-root", type=str, default="results")
    p.add_argument("--modes", type=str, default="pubhealth,gold,answer,docs",
                   help="Comma-separated modes to sweep.")
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    analyze(modes=modes, results_root=args.results_root, output=args.output)


if __name__ == "__main__":
    main()
