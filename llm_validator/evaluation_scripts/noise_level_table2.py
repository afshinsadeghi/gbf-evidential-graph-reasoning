#!/usr/bin/env python3
"""
noise_level_table2.py: Table 2 of the paper (noise level per benchmark).

  Neutral triples (%)   share of all matched triples with score E = 0
  Misleading claims (%) per gold class, over claims with at least one matched triple:
      CONF  more refuting (E < 0) than supporting (E > 0) triples
      REJ   more supporting (E > 0) than refuting (E < 0) triples
      NEI   at least one polar triple (E != 0)

Inputs (paper layout, produced by the pipeline):
  scored triples   results/scores_averitec_thr060/<mode>/scored_triples_<mode>.csv
                   (PubHealth runs in docs mode: .../pubhealth/scored_triples_docs.csv)
  gold labels      human_verdict column of the κ_refute prediction CSVs written by
                   generate_kappa_refute_csvs.py (newest evaluation_scripts/kappa_refute_csvs_*/)

Usage:
    python evaluation_scripts/noise_level_table2.py
    python evaluation_scripts/noise_level_table2.py --results-root results --labels-dir <dir>

Offline, no LLM calls. Writes evaluation_scripts/noise_level_table2_<YYYYMMDD_HHMMSS>.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict
from datetime import datetime

csv.field_size_limit(10 ** 8)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODES = ["gold", "answer", "docs", "pubhealth"]
SCORED_NAME = {"gold": "gold", "answer": "answer", "docs": "docs", "pubhealth": "docs"}


def norm(v: str):
    v = (v or "").upper()
    if "CONFIRMED" in v and "REJECTED" not in v:
        return "CONF"
    if "REJECTED" in v and "CONFIRMED" not in v:
        return "REJ"
    if any(k in v for k in ("INSUFFICIENT", "CONFLICTING", "NEI", "NOT ENOUGH", "MIXTURE", "UNPROVEN")):
        return "NEI"
    return None


def load_scores(path: str):
    scores = defaultdict(list)
    for row in csv.DictReader(open(path)):
        try:
            scores[row["claim_id"]].append(float(row["score"] or 0))
        except ValueError:
            scores[row["claim_id"]].append(0.0)
    return scores


def table_row(scores, labels):
    all_e = [e for es in scores.values() for e in es]
    neutral = 100 * sum(e == 0 for e in all_e) / len(all_e)
    pos = lambda es: sum(e > 0 for e in es)
    neg = lambda es: sum(e < 0 for e in es)
    rules = {"CONF": lambda es: neg(es) > pos(es),
             "REJ": lambda es: pos(es) > neg(es),
             "NEI": lambda es: pos(es) + neg(es) > 0}
    out = {"neutral": neutral}
    for cls, rule in rules.items():
        claims = [c for c, l in labels.items() if l == cls and c in scores]
        out[cls] = 100 * sum(rule(scores[c]) for c in claims) / max(len(claims), 1)
        out[f"n_{cls}"] = len(claims)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(REPO, "results"))
    ap.add_argument("--labels-dir", default=None, help="folder with the κ_refute prediction CSVs")
    a = ap.parse_args()
    labels_dir = a.labels_dir or sorted(glob.glob(os.path.join(REPO, "evaluation_scripts", "kappa_refute_csvs_2*")))[-1]

    lines = ["# Table 2: noise level per benchmark", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M:%S}. Labels from `{os.path.relpath(labels_dir, REPO)}`.", "",
             "| Benchmark | Neutral triples (%) | Misleading CONF (%) | Misleading REJ (%) | Misleading NEI (%) |",
             "|---|---|---|---|---|"]
    for mode in MODES:
        scored = os.path.join(a.results_root, "scores_averitec_thr060", mode, f"scored_triples_{SCORED_NAME[mode]}.csv")
        label_csv = glob.glob(os.path.join(labels_dir, f"kg_comparison_result_{mode}_hgbf_dst_hybrid_kappa_refute_*.csv"))
        if not (os.path.exists(scored) and label_csv):
            lines.append(f"| {mode} | missing input | | | |")
            continue
        labels = {r["claim_id"]: norm(r["human_verdict"]) for r in csv.DictReader(open(label_csv[0]))}
        r = table_row(load_scores(scored), labels)
        lines.append(f"| {mode} | {r['neutral']:.1f} | {r['CONF']:.1f} | {r['REJ']:.1f} | {r['NEI']:.1f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    out = os.path.join(REPO, "evaluation_scripts", f"noise_level_table2_{datetime.now():%Y%m%d_%H%M%S}.md")
    open(out, "w").write(text)
    print("wrote", out)


if __name__ == "__main__":
    main()
