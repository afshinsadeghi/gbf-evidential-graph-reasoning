#!/usr/bin/env python3
"""
GraphRAG-Adapted Summary Baseline
=================================

Implements the summarization step from Microsoft GraphRAG (Edge et al., 2024,
Appendix E) as a fact-checking baseline.

Two retrieval variants — run BOTH to isolate different contributions
-------------------------------------------------------------------

    --retrieval steiner   (default)
        Uses the same retrieved triples as our pipeline (Steiner-tree
        subgraph, filtered by 4-axis scoring). This isolates the
        *summarization step*: it asks "does GraphRAG's summarization
        prompt add anything on top of the same retrieval we already use?"
        Likely lands near LLM-as-judge (summarization is lossy).

    --retrieval onehop    (GraphRAG-lite)
        1-hop expansion from claim entities, no Steiner minimization,
        no 4-axis filtering. This isolates the *retrieval mechanism*:
        it asks "if GraphRAG had our LLM back-end but used its own
        style of retrieval, how would it do?"
        REQUIRES a working onehop_retrieve() implementation — currently
        a stub. See the WIRING NOTE below.

    --retrieval both
        Runs both variants sequentially.

What is omitted from the original GraphRAG paper
------------------------------------------------
* Map-reduce over communities: our per-claim retrieval fits in one
  LLM call, so map-reduce reduces to a single map step.
* Leiden community detection: our upstream retrieval produces the
  per-claim relevant subgraph directly.

Verdict-prompt fairness
-----------------------
Both baselines use a VERDICT_PROMPT that matches the LLM-as-judge prompt
(kg_comparison_verifier.py, verify_with_kg_direct) VERBATIM up to the
substitution of {formatted_triples} → {community_report}. This ensures the
comparison against Vanilla-LLM and LLM-as-judge is fair on prompt phrasing
and label set. Do not modify the verdict prompt without matching all three.

Cite
----
Edge, D., Trinh, H., Cheng, N., et al. (2024). "From Local to Global: A
Graph RAG Approach to Query-Focused Summarization." arXiv:2404.16130.

Output CSV format matches the existing kg_comparison_result_*.csv convention
so run_pairwise_bootstrap_ci.py and other analysis scripts work unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# Local LLM caller — same convention as run_hgbf_dst.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _import_llm_caller(name: str):
    if name in ("gpt", "gpt-4.1"):
        from simple_llm_caller_gpt import SimpleLLMCaller
    elif name in ("gemma", "gemma-27b"):
        from simple_llm_caller_gemma import SimpleLLMCaller
    elif name in ("qwen",):
        from simple_llm_caller_qwen import SimpleLLMCaller
    elif name in ("llama", "llama-70b"):
        from simple_llm_caller_lamma import SimpleLLMCaller
    else:
        from simple_llm_caller_gpt import SimpleLLMCaller
    return SimpleLLMCaller


# ------------------------------------------------------------------
# Prompts
# ------------------------------------------------------------------

# GraphRAG community-summary prompt (Edge et al. 2024, Appendix E), VERBATIM.
# Do not prompt-engineer this into competitiveness — the point of the baseline
# is to show what GraphRAG's summarization prompt actually produces.
SUMMARIZE_PROMPT = """
You are a helpful assistant responsible for generating a comprehensive summary of the data provided below.
Given one or more entities, and a list of descriptions, all related to the same entity or group of entities.
Please concatenate all of these into a single, comprehensive description. Make sure to include information collected from all the descriptions.
If the provided descriptions are contradictory, please resolve the contradictions and provide a single, coherent summary.
Make sure it is written in third person, and include the entity names so we have the full context.
Limit the final description length to {max_length} words.

#######
-Data-
Entities: {entity_name}
Description List: {description_list}
#######
Output:
"""

# Verdict prompt — CLONES kg_comparison_verifier.py verify_with_kg_direct verbatim,
# except {formatted_triples} → {community_report}. Fairness of comparison against
# Vanilla-LLM and LLM-as-judge depends on this being IDENTICAL prompt phrasing
# and IDENTICAL label set.
VERDICT_PROMPT = """
        You are an expert at evaluating evidence for claims. Your task is to judge whether a claim
        is true or false based on the knowledge graph triples below.

        Claim: {claim}

        Reference knowledge graph:
        {community_report}

        Based on this evidence as a whole, determine if the claim is CONFIRMED, REJECTED, or if the
        evidence is conflicting or insufficient to decide (INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE).

        Format your response as follows:

        Analysis:
        [Your analysis of how the evidence as a whole relates to the claim]

        Verdict: [CONFIRMED/REJECTED/INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE]
        """


# ------------------------------------------------------------------
# I/O helpers
# ------------------------------------------------------------------

def load_scored_triples(path: str) -> Dict[str, List[Dict]]:
    """Read scored_triples_<mode>_4axis.csv, group rows by claim_id."""
    by_claim: Dict[str, List[Dict]] = defaultdict(list)
    if not os.path.exists(path):
        return dict(by_claim)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            cid = r.get("claim_id", "").strip()
            if cid:
                by_claim[cid].append(r)
    return dict(by_claim)


def load_claims(claims_dir: str) -> Dict[str, str]:
    """Read claim_<id>.txt files. Same convention as the verifier."""
    out: Dict[str, str] = {}
    if not claims_dir or not os.path.isdir(claims_dir):
        return out
    for name in os.listdir(claims_dir):
        m = re.match(r"^claim_(\d+)\.txt$", name)
        if not m:
            continue
        cid = m.group(1)
        try:
            with open(os.path.join(claims_dir, name)) as f:
                out[cid] = f.read().strip()
        except Exception:
            pass
    return out


def load_gold_and_vanilla(gbf_csv: str) -> Dict[str, Dict[str, str]]:
    """Read the primary DST CSV for gold labels + Vanilla-LLM baseline verdicts."""
    out: Dict[str, Dict[str, str]] = {}
    if not os.path.exists(gbf_csv):
        return out
    with open(gbf_csv, newline="") as f:
        for r in csv.DictReader(f):
            cid = r["claim_id"].strip()
            out[cid] = {
                "human_verdict": r.get("human_verdict", "").strip(),
                "without_kg_verdict": r.get("without_kg_verdict", "").strip(),
                "answer_verdict": r.get("answer_verdict", "").strip(),
                "claim": r.get("claim", "").strip(),
            }
    return out


# ------------------------------------------------------------------
# Retrieval variants
# ------------------------------------------------------------------

def steiner_retrieve(cid: str,
                     triples_by_claim: Dict[str, List[Dict]],
                     max_triples: int) -> List[Dict]:
    """Use the pre-computed Steiner-tree scored triples for this claim."""
    tripls = triples_by_claim.get(cid, [])
    if len(tripls) > max_triples:
        tripls = tripls[:max_triples]
    return tripls


def onehop_retrieve(cid: str,
                    claim_text: str,
                    max_triples: int,
                    kg_root: Optional[str] = None) -> List[Dict]:
    """
    GraphRAG-lite retrieval: 1-hop expansion from claim entities.

    ==========================  WIRING NOTE  ==========================
    Implementation depends on where the local KG is stored and how
    entities are extracted from claims. Typical steps for AVeriTeC:

      1. Extract entities from `claim_text` — either via an existing NER
         module or an LLM entity-extraction call.
      2. For each extracted entity, look up all triples where the entity
         appears as subject or object in the local KG dump for this
         dataset (e.g. data/paper_v2_out_kg_emb_thr060/ or similar).
      3. Deduplicate and cap at `max_triples`.

    Left as a stub because the KG layout differs across datasets
    (docs / gold / answer / pubhealth use different extractions). Return
    an empty list to make the baseline degrade to "no evidence" — that
    itself is a useful signal.

    Substituting your own retrieval here changes ONLY this function;
    the rest of the pipeline is unchanged.
    ===================================================================
    """
    # STUB — returns empty list. See WIRING NOTE above.
    return []


# ------------------------------------------------------------------
# GraphRAG-adapted summary + verdict
# ------------------------------------------------------------------

def format_entities_and_descriptions(triples: List[Dict]) -> Tuple[str, str]:
    """
    Convert retrieved triples into the "Entities" and "Description List"
    format expected by SUMMARIZE_PROMPT.
    """
    entities: List[str] = []
    seen: set = set()
    descriptions: List[str] = []
    for t in triples:
        s = t.get("subject", "").replace("_", " ").strip()
        p = t.get("predicate", "").replace("_", " ").strip()
        o = t.get("object", "").replace("_", " ").strip()
        if not (s and p and o):
            continue
        if s and s not in seen:
            entities.append(s); seen.add(s)
        if o and o not in seen:
            entities.append(o); seen.add(o)
        descriptions.append(f"{s} {p} {o}.")
    return ", ".join(entities), "\n".join(descriptions)


VERDICT_RE = re.compile(r"Verdict:\s*([^\n]+)", re.IGNORECASE)


def parse_verdict(raw: str) -> str:
    """
    Parse the LLM response following the "Analysis: ... Verdict: X" format.
    On any parse failure, return NEI — NEVER a polar guess, since a silent
    fallback would inflate whichever class is picked.
    """
    NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
    if not raw:
        return NEI
    m = VERDICT_RE.search(raw)
    if m:
        line = m.group(1).strip().upper()
    else:
        # No "Verdict:" line found — check whole response for a label
        line = raw.strip().upper()

    # Order matters: check exact / long-form labels first to avoid partial matches
    if "INSUFFICIENT" in line or "CONFLICTING" in line or line.startswith("NEI"):
        return NEI
    if "CONFIRMED" in line and "REJECTED" not in line:
        return "CONFIRMED"
    if "REJECTED" in line and "CONFIRMED" not in line:
        return "REJECTED"
    # Any ambiguity → NEI
    return NEI


def process_claim(
    cid: str,
    claim_text: str,
    triples: List[Dict],
    caller,
    cache: Dict[str, Dict],
    max_summary_words: int,
    dry_run: bool = False,
    debug: bool = False,
) -> Dict[str, str]:
    """Two LLM calls per claim: summarize → verdict."""
    if cid in cache:
        return cache[cid]

    if not triples:
        summary = "(no retrieved evidence available)"
        verdict_raw = "Verdict: INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
    elif dry_run:
        summary = "(dry-run: skipped LLM call)"
        verdict_raw = "Verdict: INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
    else:
        entities, description_list = format_entities_and_descriptions(triples)
        summarize_query = SUMMARIZE_PROMPT.format(
            max_length=max_summary_words,
            entity_name=entities,
            description_list=description_list,
        )
        try:
            summary = caller.call(summarize_query)
        except Exception as e:
            summary = f"(LLM summary error: {e})"

        verdict_query = VERDICT_PROMPT.format(
            claim=claim_text or "(no claim text)",
            community_report=summary,
        )
        try:
            verdict_raw = caller.call(verdict_query)
        except Exception as e:
            verdict_raw = f"ERROR: {e}"

    if debug:
        print(f"[graphrag-baseline] cid={cid}", file=sys.stderr)
        print(f"  summary (first 250 chars): {summary[:250]}", file=sys.stderr)
        print(f"  raw verdict (first 200 chars): {verdict_raw[:200]}", file=sys.stderr)

    parsed = parse_verdict(verdict_raw)
    out = {
        "community_report": summary,
        "verdict_raw": verdict_raw,
        "verdict": parsed,
    }
    cache[cid] = out
    return out


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="GraphRAG-adapted summary baseline (Edge et al. 2024) with two retrieval variants."
    )
    # Dataset selection
    parser.add_argument("--datasets", type=str, default="averitec",
                        help="Comma-separated: averitec, pubhealth (currently unused — modes drive selection).")
    parser.add_argument("--modes", type=str, default="docs gold answer pubhealth",
                        help="Space-separated modes to run.")
    # Single-mode invocation (used by the shell wrapper)
    parser.add_argument("--scored-triples", type=str, default=None,
                        help="Path to scored_triples_<mode>_4axis.csv (single-mode).")
    parser.add_argument("--gbf-csv", type=str, default=None,
                        help="Path to primary DST CSV (single-mode).")
    parser.add_argument("--claims-dir", type=str, default="",
                        help="Optional: directory of claim_<id>.txt files (fallback).")
    parser.add_argument("--mode", type=str, default=None,
                        help="Dataset label used in output filenames (single-mode).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory to write results (single-mode).")
    # Common
    parser.add_argument("--retrieval", type=str, default="steiner",
                        choices=["steiner", "onehop", "both"],
                        help="Retrieval variant: steiner (default, isolates summarization) / "
                             "onehop (GraphRAG-lite, isolates retrieval) / both.")
    parser.add_argument("--llm-model", type=str, default="gpt-4.1")
    parser.add_argument("--limit", "--max-claims", dest="limit", type=int, default=0,
                        help="Process only first N claims (0 = all).")
    parser.add_argument("--max-summary-words", type=int, default=200,
                        help="GraphRAG default is 500; we use 200. WORTH CHECKING at 100 and 300 "
                             "before fixing — too short drops evidence, too long is triple restatement. "
                             "Report the value used in the paper.")
    parser.add_argument("--max-triples-in-prompt", type=int, default=30)
    parser.add_argument("--cache-file", type=str, default=None)
    parser.add_argument("--save-reports", action="store_true",
                        help="Save community reports to disk (recommended on first run — read 10 "
                             "reports to check whether the entity-centric prompt preserves "
                             "verdict-relevant detail or dissolves it into biography).")
    parser.add_argument("--dry-run", action="store_true",
                        help="No LLM calls — outputs NEI for every claim. Smoke tests path resolution.")
    parser.add_argument("--debug-samples", type=int, default=3)
    args = parser.parse_args()

    # Retrieval variants to run
    retrievals: List[str] = ["steiner", "onehop"] if args.retrieval == "both" else [args.retrieval]

    # Init LLM caller once
    LLMCallerCls = _import_llm_caller(args.llm_model)
    caller = None if args.dry_run else LLMCallerCls()

    # Single-mode direct invocation path
    if args.scored_triples and args.gbf_csv and args.mode and args.output_dir:
        for retr in retrievals:
            _run_one(
                mode=args.mode,
                scored_triples_path=args.scored_triples,
                gbf_csv_path=args.gbf_csv,
                claims_dir=args.claims_dir,
                output_dir=args.output_dir,
                retrieval=retr,
                caller=caller,
                args=args,
            )
        return

    # Multi-mode invocation path — assumes default REPO_ROOT layout
    repo_root = os.environ.get("REPO_ROOT",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    modes = args.modes.split()
    base_out = os.path.join(repo_root, "results", "graphrag_baseline")
    os.makedirs(base_out, exist_ok=True)

    for mode in modes:
        st_path, gbf_path, cdir = _resolve_mode_paths(repo_root, mode)
        if not st_path or not os.path.exists(st_path):
            print(f"[SKIP] {mode}: scored triples not found at {st_path}", file=sys.stderr)
            continue
        if not gbf_path or not os.path.exists(gbf_path):
            print(f"[SKIP] {mode}: primary DST CSV not found", file=sys.stderr)
            continue
        for retr in retrievals:
            out_dir = os.path.join(base_out, f"{mode}_thr060_4axis")
            os.makedirs(out_dir, exist_ok=True)
            _run_one(
                mode=mode,
                scored_triples_path=st_path,
                gbf_csv_path=gbf_path,
                claims_dir=cdir,
                output_dir=out_dir,
                retrieval=retr,
                caller=caller,
                args=args,
            )


def _resolve_mode_paths(repo_root: str, mode: str) -> Tuple[str, str, str]:
    """Return (scored_triples_path, gbf_csv_path, claims_dir) for a mode."""
    import glob as _g
    if mode in ("docs", "gold", "answer"):
        st = os.path.join(repo_root, "results", "scores_averitec_thr060", mode,
                          f"scored_triples_{mode}_4axis.csv")
        gbf_glob = os.path.join(repo_root, "results", "scores_averitec_thr060", mode,
                                f"kg_comparison_result_{mode}_dst_*.csv")
        candidates = sorted(_g.glob(gbf_glob))
        gbf = candidates[-1] if candidates else ""
        cdir = os.path.join(repo_root, "data", "kg_extraction_all_v2")
        return st, gbf, cdir
    if mode == "pubhealth":
        st = os.path.join(repo_root, "results", "scores_averitec_thr060", "pubhealth",
                          "scored_triples_pubhealth_4axis.csv")
        gbf_glob = os.path.join(repo_root, "results", "scores_averitec_thr060", "pubhealth",
                                "kg_comparison_result_docs_dst_*.csv")
        candidates = sorted(_g.glob(gbf_glob))
        gbf = candidates[-1] if candidates else ""
        cdir = os.path.join(repo_root, "data", "paper_v2_out_kg_pubhealth_emb_thr060")
        return st, gbf, cdir
    return "", "", ""


def _run_one(mode: str, scored_triples_path: str, gbf_csv_path: str,
             claims_dir: str, output_dir: str, retrieval: str,
             caller, args) -> None:
    print(f"\n[graphrag-baseline] mode={mode}  retrieval={retrieval}  llm={args.llm_model}"
          f"  dry_run={args.dry_run}", file=sys.stderr)
    print(f"  scored-triples: {scored_triples_path}", file=sys.stderr)
    print(f"  gbf-csv:        {gbf_csv_path}", file=sys.stderr)
    print(f"  output-dir:     {output_dir}", file=sys.stderr)

    triples_by_claim = load_scored_triples(scored_triples_path)
    gbf_data = load_gold_and_vanilla(gbf_csv_path)
    claims_from_dir = load_claims(claims_dir)
    print(f"  loaded: {len(triples_by_claim)} claims with triples, "
          f"{len(gbf_data)} rows in gbf, {len(claims_from_dir)} claim texts", file=sys.stderr)

    cache: Dict[str, Dict] = {}
    cache_file = args.cache_file or os.path.join(
        output_dir, f"graphrag_summary_cache_{mode}_{retrieval}.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                cache = json.load(f)
            print(f"  loaded {len(cache)} cached predictions", file=sys.stderr)
        except Exception as e:
            print(f"  WARNING: cache load failed: {e}", file=sys.stderr)

    reports_dir = None
    if args.save_reports:
        reports_dir = os.path.join(output_dir, f"community_reports_{mode}_{retrieval}")
        os.makedirs(reports_dir, exist_ok=True)

    ordered_cids = list(gbf_data.keys())
    if args.limit > 0:
        ordered_cids = ordered_cids[: args.limit]

    debug_left = args.debug_samples
    t0 = time.time()
    out_rows: List[Dict[str, str]] = []
    for i, cid in enumerate(ordered_cids):
        row = gbf_data[cid]
        claim_text = row.get("claim") or claims_from_dir.get(cid, "")

        if retrieval == "steiner":
            triples = steiner_retrieve(cid, triples_by_claim, args.max_triples_in_prompt)
        elif retrieval == "onehop":
            triples = onehop_retrieve(cid, claim_text, args.max_triples_in_prompt)
        else:
            triples = []

        pred = process_claim(
            cid=cid, claim_text=claim_text, triples=triples,
            caller=caller, cache=cache,
            max_summary_words=args.max_summary_words,
            dry_run=args.dry_run,
            debug=(debug_left > 0),
        )
        if debug_left > 0:
            debug_left -= 1

        if reports_dir and not args.dry_run:
            with open(os.path.join(reports_dir, f"report_{cid}.txt"), "w") as f:
                f.write(f"CLAIM: {claim_text}\n\n")
                f.write(f"COMMUNITY REPORT:\n{pred['community_report']}\n\n")
                f.write(f"RAW VERDICT:\n{pred['verdict_raw']}\n\n")
                f.write(f"PARSED VERDICT: {pred['verdict']}\n")

        out_rows.append({
            "claim_id": cid,
            "human_verdict": row.get("human_verdict", ""),
            "answer_verdict": row.get("answer_verdict", ""),
            "without_kg_verdict": row.get("without_kg_verdict", ""),
            "with_kg_verdict": pred["verdict"],   # GraphRAG-baseline verdict → schema-compatible column
            "with_kg_vs_human_is_correct":
                str(pred["verdict"] == row.get("human_verdict", "")),
        })

        if (i + 1) % 25 == 0:
            with open(cache_file, "w") as f:
                json.dump(cache, f)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(ordered_cids)}  elapsed={time.time()-t0:.1f}s", file=sys.stderr)

    with open(cache_file, "w") as f:
        json.dump(cache, f)

    ts = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(
        output_dir,
        f"kg_comparison_result_{mode}_graphrag_summary_{retrieval}_{ts}.csv",
    )
    fieldnames = ["claim_id", "with_kg_verdict", "human_verdict", "answer_verdict",
                  "with_kg_vs_human_is_correct", "without_kg_verdict"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"  wrote predictions: {csv_path}", file=sys.stderr)

    _quick_report(out_rows, mode, retrieval, output_dir, ts)


def _quick_report(rows, mode: str, retrieval: str, output_dir: str, ts: str):
    CLASSES = ("CONFIRMED", "REJECTED", "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE")
    pairs = [(r["with_kg_verdict"].strip(), r["human_verdict"].strip()) for r in rows
             if r["human_verdict"].strip()]
    n = len(pairs)
    if n == 0:
        print("  no valid rows for metrics", file=sys.stderr); return
    correct = sum(1 for p, g in pairs if p == g)
    macf1 = 0.0; per_cls = {}
    for cls in CLASSES:
        tp = sum(1 for p, g in pairs if p == cls and g == cls)
        fp = sum(1 for p, g in pairs if p == cls and g != cls)
        fn = sum(1 for p, g in pairs if p != cls and g == cls)
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        macf1 += f1
        per_cls[cls] = {"P": pr, "R": rc, "F1": f1, "tp": tp, "fp": fp, "fn": fn}
    macf1 /= 3.0
    acc = correct / n

    txt_path = os.path.join(output_dir,
        f"graphrag_summary_metrics_{mode}_{retrieval}_{ts}.txt")
    with open(txt_path, "w") as f:
        f.write(f"GraphRAG-Adapted-Summary metrics — mode={mode}  retrieval={retrieval}\n")
        f.write("=" * 64 + "\n\n")
        f.write(f"Total claims evaluated: {n}\n\n")
        f.write(f"Accuracy: {100*acc:.2f}%\n")
        f.write(f"Macro-F1: {100*macf1:.2f}%\n\n")
        for cls, m in per_cls.items():
            f.write(f"  {cls:40s}  P={100*m['P']:6.2f}%  R={100*m['R']:6.2f}%  "
                    f"F1={100*m['F1']:6.2f}%   (tp={m['tp']}, fp={m['fp']}, fn={m['fn']})\n")
    print(f"  wrote metrics: {txt_path}", file=sys.stderr)
    print(f"  Accuracy: {100*acc:.2f}%   Macro-F1: {100*macf1:.2f}%", file=sys.stderr)


if __name__ == "__main__":
    main()
