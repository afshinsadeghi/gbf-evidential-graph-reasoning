#!/usr/bin/env python3
"""
run_hgbf_dst.py
---------------
Top-level driver for Hierarchical GBF-DST.

Reads:
    --scored-triples <path>  scored_triples_<mode>.csv from the primary
                             scorer (or rescored variant). Provides per-
                             triple (E, W, polarity, reasoning).
    --gbf-csv        <path>  primary GBF result CSV. Provides ground truth
                             (human_verdict, answer_verdict) and Vanilla-
                             LLM fallback (without_kg_verdict).
    --claims-dir     <path>  directory of claim_<id>.txt files.

Writes:
    <output-dir>/kg_comparison_result_<mode>_hgbf_dst_<ts>.csv
                             Bootstrap-CI-compatible predictions.
    <output-dir>/kg_comparison_result_<mode>_hgbf_dst_hybrid_<ts>.csv
                             Same with Vanilla-LLM fallback on NEI.
    <output-dir>/group_id_cache_<mode>.json
                             LLM group-identification cache.
    <output-dir>/dag_dumps_<mode>_<ts>.txt
                             Per-claim DAG structure (first 20 claims) for
                             inspection.
    <output-dir>/hgbf_dst_metrics_<mode>_<ts>.txt
                             Summary metrics (accuracy + macro-F1 vs
                             human_verdict, pure DST + Hybrid).

Usage:
    python3 run_hgbf_dst.py \
        --scored-triples results/scores_averitec_baseline_rescored_indirect/gold/scored_triples_gold.csv \
        --gbf-csv        results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_gold_dst_<ts>.csv \
        --claims-dir     data/averitec/claims \
        --mode           gold \
        --output-dir     results/graphical_GBF-DST/gold \
        --llm-model      gpt-4.1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict, Counter
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Path setup: this file lives at src/pipeline/m3_fact_check/graphical_GBF-DST/
_HERE = os.path.dirname(os.path.abspath(__file__))
_M3   = os.path.abspath(os.path.join(_HERE, ".."))
if _HERE not in sys.path: sys.path.insert(0, _HERE)
if _M3 not in sys.path:   sys.path.insert(0, _M3)

from hgbf_dst import (   # noqa: E402
    EvidentialDAG, TripleLeaf, CompoundNode, NEI, CLASSES,
)

# group_identifier is selected at runtime via --group-identifier flag.
# Default: group_identifier (with 4-axis support)
# Ablation: group_identifier_no4axis (original, no 4-axis)
# The actual import is deferred to main() after arg parsing.
_identify_groups = None
_load_cache = None
_save_cache = None
_LLMCaller = None

def _import_group_identifier(variant: str):
    """Dynamically import the requested group_identifier variant.

    variant = "4axis"    → group_identifier.py      (default, with 4-axis)
    variant = "no4axis"  → group_identifier_no4axis.py (ablation, original)
    """
    global _identify_groups, _load_cache, _save_cache, _LLMCaller
    if variant == "no4axis":
        import group_identifier_no4axis as _gi
        print("[hgbf-dst] using group_identifier_no4axis (ablation — no 4-axis features)",
              file=sys.stderr)
    else:
        import group_identifier as _gi  # type: ignore
        print("[hgbf-dst] using group_identifier (default — with 4-axis features)",
              file=sys.stderr)
    _identify_groups = _gi.identify_groups
    _load_cache      = _gi.load_cache
    _save_cache      = _gi.save_cache
#    _LLMCaller       = _gi.LLMCaller


# ------------------------------------------------------------------
# I/O helpers
# ------------------------------------------------------------------
def load_scored(scored_csv: str) -> Dict[str, List[Dict]]:
    """Read scored_triples_<mode>.csv, group rows by claim_id."""
    per: Dict[str, List[Dict]] = defaultdict(list)
    with open(scored_csv) as f:
        for r in csv.DictReader(f):
            cid = r.get("claim_id", "").strip()
            if not cid: continue
            per[cid].append({
                "subject":   r.get("subject", ""),
                "predicate": r.get("predicate", ""),
                "object":    r.get("object", ""),
                "polarity":  r.get("polarity", ""),
                "score":     r.get("score", "0"),
                "strength":  r.get("strength", "0"),
                "reasoning": r.get("reasoning", ""),
            })
    return per


def load_gbf(gbf_csv: str) -> List[Dict]:
    return list(csv.DictReader(open(gbf_csv)))


def load_claims(claims_dir: str) -> Dict[str, str]:
    """Read claim_<id>.txt files. Same convention as the verifier."""
    out: Dict[str, str] = {}
    if not os.path.isdir(claims_dir):
        return out
    for name in os.listdir(claims_dir):
        m = re.match(r'^claim_(\d+)\.txt$', name)
        if not m: continue
        cid = m.group(1)
        try:
            with open(os.path.join(claims_dir, name)) as f:
                out[cid] = f.read().strip()
        except Exception:
            continue
    return out


# ------------------------------------------------------------------
# DAG construction from group_id output
# ------------------------------------------------------------------
def build_dag(claim_id: str, claim_text: str,
              triples_for_claim: List[Dict],
              group_id_result: Dict) -> EvidentialDAG:
    """Assemble the EvidentialDAG from the raw triples and the LLM's
    group identification output.

    Triples are given 0-based IDs matching their position in
    `triples_for_claim`. The LLM used 1-based indices in `children`,
    which we translate here.
    """
    leaves: List[TripleLeaf] = []
    for i, t in enumerate(triples_for_claim):
        try:
            E = float(t.get("score", 0.0) or 0.0)
            W = float(t.get("strength", 0.0) or 0.0)
        except (TypeError, ValueError):
            E, W = 0.0, 0.0
        leaves.append(TripleLeaf(
            id=str(i),
            E=E, W=W,
            subject=t.get("subject", ""),
            predicate=t.get("predicate", ""),
            object=t.get("object", ""),
            polarity=t.get("polarity", ""),
            reasoning=t.get("reasoning", ""),
        ))

    compounds: List[CompoundNode] = []
    for j, c in enumerate(group_id_result.get("compounds", [])):
        # LLM emits 1-based indices; convert to 0-based leaf IDs
        children_ids = [str(k - 1) for k in c.get("children", []) if 1 <= k <= len(leaves)]
        if not children_ids:
            continue
        compounds.append(CompoundNode(
            id=f"c{j}",
            type=c.get("type", "conjunction"),
            children=children_ids,
            rationale=c.get("rationale", ""),
            confidence=float(c.get("confidence", 1.0)),
            polarity_hint=c.get("polarity_hint", "supports"),
            E_compound=float(c.get("score", 0.0) or 0.0),
            W_compound=float(c.get("strength", 0.0) or 0.0),
            temporal_relation=c.get("temporal_relation", "") or "",
            temporal_holds=bool(c.get("temporal_holds", True)),
            aggregation_threshold=int(c.get("aggregation_threshold", 1) or 1),
            absence_topical_mass=float(c.get("absence_topical_mass", 0.0) or 0.0),
        ))

    return EvidentialDAG(
        claim_id=claim_id, claim_text=claim_text,
        leaves=leaves, compounds=compounds,
    )


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------
def compute_metrics(gbf_rows: List[Dict], preds: Dict[str, str]) -> Dict:
    valid = [r for r in gbf_rows if r.get("human_verdict") not in ("", "ERROR")]
    n = len(valid)
    if n == 0:
        return {"n": 0, "acc": 0.0, "macF1": 0.0, "per_class": {}}
    correct = sum(1 for r in valid if preds.get(r["claim_id"]) == r["human_verdict"])
    per_class = {}
    macf1 = 0.0
    for cls in CLASSES:
        tp = sum(1 for r in valid if preds.get(r["claim_id"]) == cls and r["human_verdict"] == cls)
        fp = sum(1 for r in valid if preds.get(r["claim_id"]) == cls and r["human_verdict"] != cls)
        fn = sum(1 for r in valid if preds.get(r["claim_id"]) != cls and r["human_verdict"] == cls)
        p = tp/(tp+fp) if (tp+fp) else 0
        rc = tp/(tp+fn) if (tp+fn) else 0
        f = 2*p*rc/(p+rc) if (p+rc) else 0
        per_class[cls] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc, "f1": f}
        macf1 += f
    return {"n": n, "acc": 100*correct/n, "macF1": 100*macf1/len(CLASSES),
            "per_class": per_class}


# ------------------------------------------------------------------
# CSV writers
# ------------------------------------------------------------------
def write_predictions_csv(gbf_rows: List[Dict], preds: Dict[str, str],
                          path: str) -> None:
    """Write kg_comparison_result-schema CSV that bootstrap_ci.py can read."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "claim_id", "with_kg_verdict", "human_verdict", "answer_verdict",
            "with_kg_vs_human_is_correct", "without_kg_verdict",
        ])
        w.writeheader()
        for r in gbf_rows:
            cid = r["claim_id"]
            pv = preds.get(cid, NEI)
            hv = r.get("human_verdict", "")
            w.writerow({
                "claim_id": cid,
                "with_kg_verdict": pv,
                "human_verdict": hv,
                "answer_verdict": r.get("answer_verdict", ""),
                "with_kg_vs_human_is_correct": (pv == hv) if hv else "",
                "without_kg_verdict": r.get("without_kg_verdict", ""),
            })


def write_dag_dumps(dags: List[EvidentialDAG], path: str,
                    max_claims: int = 20) -> None:
    """Human-readable DAG dumps for sanity inspection."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for i, dag in enumerate(dags[:max_claims]):
            f.write(dag.describe())
            f.write("\n\n" + "-" * 80 + "\n\n")
    print(f"[hgbf-dst] wrote DAG dumps: {path} (first {min(max_claims, len(dags))} claims)")


def write_metrics_report(metrics_pure: Dict, metrics_hybrid: Dict,
                         compound_stats: Counter, path: str,
                         mode: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = [
        f"H-GBF-DST metrics — mode = {mode}",
        "=" * 60,
        "",
        f"Total claims evaluated: {metrics_pure['n']}",
        "",
        "Compound structure statistics:",
    ]
    # Sum ONLY the compound-type counters, not the bookkeeping keys
    # (__claims_with_compound__ / __claims_flat__), otherwise the total
    # is inflated by the number of claims which distorts percentages.
    _TYPE_KEYS = ["conjunction", "chain", "temporal", "aggregation",
                  "negation_by_absence"]
    total_compounds = sum(compound_stats.get(k, 0) for k in _TYPE_KEYS)
    lines.append(f"  Total compounds emitted: {total_compounds}")
    for k in _TYPE_KEYS:
        c = compound_stats.get(k, 0)
        pct = 100 * c / max(total_compounds, 1)
        lines.append(f"    {k:22s}  {c:5d}  ({pct:5.1f}%)")
    lines.append(f"  Claims with ≥1 compound: {compound_stats.get('__claims_with_compound__', 0)}")
    lines.append(f"  Claims with NO compound (flat Yager only): {compound_stats.get('__claims_flat__', 0)}")
    lines.append("")

    for label, m in [("Pure H-GBF-DST", metrics_pure), ("Hybrid (with Vanilla-LLM fallback)", metrics_hybrid)]:
        lines.append(f"--- {label} ---")
        lines.append(f"  accuracy      : {m['acc']:.2f}%")
        lines.append(f"  macro-F1      : {m['macF1']:.2f}%")
        for cls, s in m["per_class"].items():
            short = "CONF" if cls == "CONFIRMED" else "REJ" if cls == "REJECTED" else "NEI"
            lines.append(f"    {short:>4}  P={s['precision']*100:6.2f}%  "
                         f"R={s['recall']*100:6.2f}%  F1={s['f1']*100:6.2f}%   "
                         f"(tp={s['tp']}, fp={s['fp']}, fn={s['fn']})")
        lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"[hgbf-dst] wrote metrics report: {path}")
    print("\n" + "\n".join(lines))


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-triples", type=str, required=True)
    parser.add_argument("--gbf-csv",        type=str, required=True)
    parser.add_argument("--claims-dir",     type=str, required=True)
    parser.add_argument("--mode",           type=str, required=True,
                        choices=["docs", "gold", "answer"])
    parser.add_argument("--output-dir",     type=str, required=True)
    parser.add_argument("--llm-model",      type=str, default="gpt-4.1")
    parser.add_argument("--max-claims",     type=int, default=0,
                        help="Process only first N claims (0 = all). Useful for validation.")
    parser.add_argument("--max-triples-in-prompt", type=int, default=30)
    parser.add_argument("--debug-samples",  type=int, default=3,
                        help="Print first N raw LLM responses to stderr")
    parser.add_argument("--cache-file",     type=str, default=None)
    parser.add_argument("--dump-dags",      type=int, default=20,
                        help="How many claims to include in DAG dump file")
    parser.add_argument("--group-identifier", type=str, default="4axis",
                        choices=["4axis", "no4axis"],
                        help=(
                            "Which group_identifier module to use. "
                            "'4axis' (default) = group_identifier.py with 4-axis features; "
                            "'no4axis' = group_identifier_no4axis.py (ablation, original prompt)."
                        ))
    parser.add_argument("--nei-gamma", type=float, default=1.0,
                        help=(
                            "NEI-abstention threshold γ (default 1.0 = standard argmax). "
                            "Values > 1.0 make the model less eager to abstain as NEI: "
                            "NEI wins only if m_theta > gamma * max(m_C, m_R). "
                            "Sweep {1.0, 1.2, 1.5, 2.0} to recover NEI recall at small accuracy cost."
                        ))
    parser.add_argument("--no-compound-discount", action="store_true",
                        help=(
                            "Disable Shafer discounting at the compound level (ablation). "
                            "When set, compound BBAs are NOT discounted by the LLM's confidence "
                            "in the group ID. Default: discounting ON."
                        ))
    parser.add_argument("--root-topk", type=int, default=0,
                        help=(
                            "Post-hierarchy root-level top-k filtering (default 0 = OFF). "
                            "After full hierarchy evaluation (all leaves + all compounds), "
                            "keep only the top-k root-level BBAs by m(C) and top-k by m(R) "
                            "before final Yager fusion. Suppresses count-inflation from "
                            "many weak same-direction orphan leaves. Recommended: 1."
                        ))
    parser.add_argument("--disable-negabs", action="store_true",
                        help=(
                            "Disable the negation_by_absence compound operator. Compounds "
                            "of type 'negation_by_absence' are dropped from the DAG; their "
                            "children fall through as orphan leaves (contributing only their "
                            "individual m_θ ignorance mass). Used for the closed-world "
                            "ablation: measures how much of the hierarchy's REJ commitment "
                            "depends on the local closed-world assumption baked into "
                            "negation_by_absence."
                        ))
    args = parser.parse_args()

    # Import the requested group_identifier variant BEFORE using any of its symbols
    _import_group_identifier(args.group_identifier)
    identify_groups = _identify_groups
    load_cache      = _load_cache
    save_cache      = _save_cache
    #LLMCaller       = _LLMCaller

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)

    if args.llm_model == "gpt-4.1":
        from simple_llm_caller_gpt import SimpleLLMCaller as LLMCaller
    elif args.llm_model == "Gemma-4-26B-A4B-IT" or args.llm_model == "gemma":
        from simple_llm_caller_gemma import SimpleLLMCaller as LLMCaller
    elif args.llm_model == "Qwen3.5-35B-A3B-fp8" or args.llm_model == "qwen":
        from simple_llm_caller_qwen import SimpleLLMCaller as LLMCaller
    elif args.llm_model == "llama-3.3-70b-instruct-awq" or args.llm_model == "lamma":
        from simple_llm_caller_lamma import SimpleLLMCaller as LLMCaller

    llm = LLMCaller()
    if hasattr(llm, "_set_llm_name"):
        llm._set_llm_name(args.llm_model)
    print(f"[hgbf-dst mode={args.mode}] LLM model: {args.llm_model}", file=sys.stderr)

    # Load data
    scored = load_scored(args.scored_triples)
    gbf    = load_gbf(args.gbf_csv)
    claims = load_claims(args.claims_dir)
    print(f"[hgbf-dst mode={args.mode}] {len(scored)} scored claims, "
          f"{len(gbf)} GBF rows, {len(claims)} claim texts", file=sys.stderr)

    # Cache
    cache_path = args.cache_file or os.path.join(args.output_dir,
                                                 f"group_id_cache_{args.mode}.json")
    cache = load_cache(cache_path)
    print(f"[hgbf-dst mode={args.mode}] loaded group-id cache: {len(cache)} entries",
          file=sys.stderr)

    # Prepare claim order (from gbf_rows, so we preserve the eval set)
    claim_ids = [r["claim_id"] for r in gbf
                 if r.get("human_verdict") not in ("", "ERROR")]
    if args.max_claims > 0:
        claim_ids = claim_ids[:args.max_claims]
    print(f"[hgbf-dst mode={args.mode}] processing {len(claim_ids)} claims", file=sys.stderr)

    # ---------- Main loop ----------
    debug_budget = [args.debug_samples]
    dags: List[EvidentialDAG] = []
    preds_pure: Dict[str, str] = {}
    masses_per_cid: Dict[str, Dict[str, float]] = {}   # root BBAs per claim for post-hoc analysis
    preds_hybrid: Dict[str, str] = {}
    gbf_by_cid = {r["claim_id"]: r for r in gbf}
    compound_stats: Counter = Counter()

    for n, cid in enumerate(claim_ids, 1):
        triples_for_claim = scored.get(cid, [])
        claim_text = claims.get(cid, "").strip() or f"[claim_id={cid} — text not found]"

        # Skip claims with no scored triples entirely → NEI on pure, fallback on hybrid
        if not triples_for_claim:
            preds_pure[cid] = NEI
            preds_hybrid[cid] = gbf_by_cid.get(cid, {}).get("without_kg_verdict", "") or NEI
            continue

        # Pass ALL triples (polar AND neutral) to the group identifier.
        # Neutral triples are exactly where compositional reasoning can
        # rescue signal — e.g., "X born 1950" + "Y born 1960" are E=0
        # individually but jointly support "X older than Y".
        # The prompt max cap in identify_groups() limits size.
        group_id_result = identify_groups(
            llm, cid, claim_text, triples_for_claim, cache,
            max_triples_in_prompt=args.max_triples_in_prompt,
            debug_first_n=debug_budget,
        )

        # Ablation: --disable-negabs removes negation_by_absence compounds
        # from the DAG. Their children fall through as orphan leaves.
        if args.disable_negabs:
            filtered = dict(group_id_result)
            filtered["compounds"] = [
                c for c in group_id_result.get("compounds", [])
                if c.get("type") != "negation_by_absence"
            ]
            dag = build_dag(cid, claim_text, triples_for_claim, filtered)
        else:
            dag = build_dag(cid, claim_text, triples_for_claim, group_id_result)
        # Apply ablation knobs: compound discount and NEI-abstention gamma
        dag.apply_compound_discount = not args.no_compound_discount
        verdict, mass = dag.evaluate(nei_gamma=args.nei_gamma,
                                     root_topk=args.root_topk)
        preds_pure[cid] = verdict
        # Capture root BBA (per-claim m_C, m_R, m_theta, K) for post-hoc analysis
        # (Bel/Pl decision rules, asymmetric-norm re-scoring, adequacy discounts)
        masses_per_cid[cid] = {
            "m_C": mass["m_C"], "m_R": mass["m_R"], "m_theta": mass["m_theta"],
            "K": mass.get("K", 0.0),
            "n_compounds": len(dag.compounds),
            "n_orphan_leaves": len([leaf for leaf in dag.leaves
                                    if leaf.id not in {c_leaf for c in dag.compounds for c_leaf in c.children}])
                                    if hasattr(dag, "leaves") else 0,
        }

        # Hybrid: fallback to Vanilla-LLM on NEI
        if verdict == NEI:
            fb = gbf_by_cid.get(cid, {}).get("without_kg_verdict", "") or NEI
            preds_hybrid[cid] = fb
        else:
            preds_hybrid[cid] = verdict

        # Compound stats
        n_comps = len(dag.compounds)
        if n_comps > 0:
            compound_stats["__claims_with_compound__"] += 1
            for c in dag.compounds:
                compound_stats[c.type] += 1
        else:
            compound_stats["__claims_flat__"] += 1

        dags.append(dag)

        # Progress + periodic cache save
        if n % 25 == 0:
            save_cache(cache, cache_path)
            print(f"[hgbf-dst mode={args.mode}] processed {n}/{len(claim_ids)} claims", file=sys.stderr)

    # Final cache save
    save_cache(cache, cache_path)

    # ---------- Fill in preds for claim_ids NOT processed (max_claims cut-off) ----------
    for r in gbf:
        cid = r["claim_id"]
        if cid not in preds_pure:
            preds_pure[cid] = NEI
        if cid not in preds_hybrid:
            preds_hybrid[cid] = r.get("without_kg_verdict", "") or NEI

    # ---------- Metrics ----------
    m_pure = compute_metrics(gbf, preds_pure)
    m_hyb  = compute_metrics(gbf, preds_hybrid)

    # ---------- Write outputs ----------
    pred_pure_path = os.path.join(args.output_dir,
                                  f"kg_comparison_result_{args.mode}_hgbf_dst_{ts}.csv")
    pred_hyb_path  = os.path.join(args.output_dir,
                                  f"kg_comparison_result_{args.mode}_hgbf_dst_hybrid_{ts}.csv")
    write_predictions_csv(gbf, preds_pure,   pred_pure_path)
    write_predictions_csv(gbf, preds_hybrid, pred_hyb_path)
    print(f"[hgbf-dst mode={args.mode}] wrote predictions:\n  {pred_pure_path}\n  {pred_hyb_path}")

    dump_path = os.path.join(args.output_dir, f"dag_dumps_{args.mode}_{ts}.txt")
    write_dag_dumps(dags, dump_path, max_claims=args.dump_dags)

    metrics_path = os.path.join(args.output_dir, f"hgbf_dst_metrics_{args.mode}_{ts}.txt")
    write_metrics_report(m_pure, m_hyb, compound_stats, metrics_path, args.mode)

    # ---------- Emit per-claim root masses (for Bel/Pl, asymmetric-norm, m_θ-adequacy analyses) ----------
    masses_path = os.path.join(args.output_dir, f"hgbf_masses_{args.mode}_{ts}.csv")
    gbf_by_cid = {r["claim_id"]: r for r in gbf}
    with open(masses_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "human_verdict", "current_verdict", "hybrid_verdict",
                    "m_C", "m_R", "m_theta", "K", "n_compounds", "n_orphan_leaves"])
        for cid in sorted(masses_per_cid.keys()):
            m = masses_per_cid[cid]
            hv = gbf_by_cid.get(cid, {}).get("human_verdict", "")
            w.writerow([
                cid, hv,
                preds_pure.get(cid, ""), preds_hybrid.get(cid, ""),
                f"{m['m_C']:.6f}", f"{m['m_R']:.6f}", f"{m['m_theta']:.6f}",
                f"{m.get('K', 0.0):.6f}",
                m.get("n_compounds", 0),
                m.get("n_orphan_leaves", 0),
            ])
    print(f"[hgbf-dst] wrote root masses: {masses_path}")


if __name__ == "__main__":
    main()
