#!/usr/bin/env python3
"""
run_pairwise_bootstrap_ci.py
-----------------------------
Auto-discovers the LATEST kg_comparison_result_*.csv for each named baseline
directory below, for each retrieval MODE ("docs", "gold", "answer"), builds a
pairs file (bootstrap_ci.py's --pairs format) with the headline ablation-table
comparisons, and runs bootstrap_ci.py over it.

Every pair is *within a single mode*: an ablation only makes sense when both
methods evaluated the same set of retrieved triples. GBF-docs vs Dempster-docs
is meaningful; GBF-docs vs Dempster-gold is not, and the script never emits
such a mixed pair.

No hardcoded timestamps: every rerun of the underlying baselines just works
the next time this script runs, since each baseline's LATEST file is picked
up automatically.

Backwards-compat: baselines that live in mode-untagged folders (`gpt_dempster`
without a `_docs`/`_gold`/`_answer` suffix, from the pre-mode-loop version of
`run_all_ablations.sh`) still work — the script inspects the actual result
CSV filenames for the mode token and groups them accordingly, regardless of
whether the containing folder is tagged with the mode or not.

All paths are resolved as absolute, relative to this script's own location --
not the caller's cwd (run_all_ablations.sh's config-relative-path bug is
exactly the mistake this avoids).

The pairs file is written TAB-separated, not comma-separated: this repo's own
absolute path may contain a literal comma (e.g. a synced cloud folder),
which would corrupt comma-separated fields containing full paths.
bootstrap_ci.py's read_pairs_file already prefers tabs when present.

Usage:
    python3 run_pairwise_bootstrap_ci.py
    python3 run_pairwise_bootstrap_ci.py --output-dir results/scores_averitec_baseline/bootstrap_ci
    python3 run_pairwise_bootstrap_ci.py --modes docs,gold   # skip 'answer'
"""
import argparse
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))

RESULT_FILENAME_RE = re.compile(
    r'^kg_comparison_result_(?P<mode>docs|gold|answer)_(?P<fusion>.+)_(?P<ts>\d{8}_\d{6})\.csv$'
)

# label -> LIST of candidate directories to look inside. The first directory
# that yields a mode-matching result CSV wins. We list both the mode-tagged
# folder (produced by run_all_ablations.sh's mode loop) and the mode-untagged
# fallback (produced by pre-mode-loop versions) so this script works either way.
BASELINE_DIR_CANDIDATES: Dict[str, List[str]] = {
    "GBF":             ["results/scores_averitec_v2/gpt_dst_fresh"],
    "LLM-as-judge":    ["results/scores_averitec_v2/gpt_llm"],
    "Bayesian":        ["results/scores_averitec_v2/gpt_bayesian"],
    "Dempster":        [
        "results/scores_averitec_baseline/gpt_dempster_{mode}",
        "results/scores_averitec_baseline/gpt_dempster",
    ],
    "GBF-no-discount": [
        "results/scores_averitec_baseline/gpt_dst_no_discount_{mode}",
        "results/scores_averitec_baseline/gpt_dst_no_discount",
    ],
    "Vanilla-LLM (no KG)": [
        "results/scores_averitec_baseline/vanilla_llm_no_kg",
    ],
}

# Within-mode pairs. `Vanilla-LLM (no KG)` is off by default because its CSV is
# only present when make_no_kg_baseline_csv.py has been run.
HEADLINE_PAIRS: List[Tuple[str, str]] = [
    ("GBF", "LLM-as-judge"),
    ("GBF", "Bayesian"),
    ("GBF", "Dempster"),
    ("GBF", "GBF-no-discount"),
    ("GBF", "Vanilla-LLM (no KG)"),
]

# Additional useful pairs -- is the reasoning step doing anything?
ADDITIONAL_PAIRS: List[Tuple[str, str]] = [
    ("Bayesian", "LLM-as-judge"),
    ("Vanilla-LLM (no KG)", "LLM-as-judge"),
]

DEFAULT_MODES = ("docs", "gold", "answer")


def find_latest_result_csv(directory: str, mode: str) -> Optional[str]:
    """
    Latest kg_comparison_result_<mode>_*.csv in `directory` by embedded
    timestamp. Returns None if the directory doesn't exist or has no result
    CSVs matching the requested mode. NB: we filter by the mode TOKEN in the
    filename, so an "untagged" folder that mixes docs/gold/answer runs still
    produces the right per-mode picks.
    """
    if not os.path.isdir(directory):
        return None
    latest_path: Optional[str] = None
    latest_ts:   Optional[str] = None
    for name in os.listdir(directory):
        match = RESULT_FILENAME_RE.match(name)
        if not match or match.group("mode") != mode:
            continue
        ts = match.group("ts")
        if latest_ts is None or ts > latest_ts:
            latest_ts = ts
            latest_path = os.path.join(directory, name)
    return latest_path


def resolve_for_mode(mode: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Returns (resolved, missing_reasons) for the given mode, where `resolved`
    is {label: absolute_path_to_latest_matching_csv} and `missing_reasons` is
    {label: human_readable_reason_it_couldn't_be_found}.
    """
    resolved: Dict[str, str] = {}
    missing:  Dict[str, str] = {}
    for label, candidates in BASELINE_DIR_CANDIDATES.items():
        found = None
        tried: List[str] = []
        for template in candidates:
            directory = os.path.join(REPO_ROOT, template.format(mode=mode))
            tried.append(directory)
            csv = find_latest_result_csv(directory, mode)
            if csv is not None:
                found = csv
                break
        if found is not None:
            resolved[label] = found
        else:
            missing[label] = (
                f"no kg_comparison_result_{mode}_*.csv in any of: "
                + ", ".join(tried)
            )
    return resolved, missing


def _rel_to_repo(path: str) -> str:
    """
    Turn an absolute path into a REPO_ROOT-relative one for path-portable
    pairs.txt files. If `path` is outside REPO_ROOT (shouldn't happen for
    normal use, but we don't want to emit e.g. "../../etc/passwd"-style
    escapes silently), fall back to the absolute path.
    """
    abs_path = os.path.abspath(path)
    rel_path = os.path.relpath(abs_path, REPO_ROOT)
    if rel_path.startswith(".." + os.sep) or rel_path == "..":
        return abs_path
    return rel_path


def write_pairs_file(pairs_path: str, per_mode_resolved: Dict[str, Dict[str, str]]) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """
    Write a single pairs.txt that spans every requested mode. Each line is a
    within-mode comparison, with labels suffixed by the mode name so
    downstream bootstrap_ci output can distinguish `GBF (docs)` from
    `GBF (gold)`. Returns (written_triples, skipped_triples) where each
    triple is (mode, label_a, label_b).

    File paths are written RELATIVE to REPO_ROOT so the same pairs.txt is
    usable from any machine that has the same repo layout — no more
    "sandbox path baked into pairs.txt breaks on the Mac" surprises.
    bootstrap_ci.read_pairs_file resolves them against its own module-
    relative REPO_ROOT at load time.
    """
    written: List[Tuple[str, str, str]] = []
    skipped: List[Tuple[str, str, str]] = []

    with open(pairs_path, "w") as f:
        f.write("# Auto-generated by run_pairwise_bootstrap_ci.py -- do not hand-edit\n")
        f.write("# the paths here, rerun this script after a fresh ablation run instead.\n")
        f.write("# Tab-separated: label_a<TAB>file_a<TAB>label_b<TAB>file_b\n")
        f.write("# Paths are RELATIVE to REPO_ROOT (the repository's top-level directory),\n")
        f.write("# so this file is portable across machines. bootstrap_ci.read_pairs_file\n")
        f.write("# resolves them at load time using its own module-relative REPO_ROOT.\n")
        f.write("# Labels are mode-tagged so within-mode pairs are unambiguous.\n\n")

        for mode in per_mode_resolved:
            resolved = per_mode_resolved[mode]
            if not resolved:
                # No baselines for this mode at all -- skip the whole block.
                continue

            f.write(f"# =============== MODE: {mode} ===============\n")
            f.write("# Headline comparisons (GBF vs everyone)\n")
            for label_a, label_b in HEADLINE_PAIRS:
                if label_a in resolved and label_b in resolved:
                    la = f"{label_a} ({mode})"
                    lb = f"{label_b} ({mode})"
                    fa = _rel_to_repo(resolved[label_a])
                    fb = _rel_to_repo(resolved[label_b])
                    f.write(f"{la}\t{fa}\t{lb}\t{fb}\n")
                    written.append((mode, label_a, label_b))
                else:
                    skipped.append((mode, label_a, label_b))
            f.write("\n# Additional pairs -- is the reasoning step doing anything?\n")
            for label_a, label_b in ADDITIONAL_PAIRS:
                if label_a in resolved and label_b in resolved:
                    la = f"{label_a} ({mode})"
                    lb = f"{label_b} ({mode})"
                    fa = _rel_to_repo(resolved[label_a])
                    fb = _rel_to_repo(resolved[label_b])
                    f.write(f"{la}\t{fa}\t{lb}\t{fb}\n")
                    written.append((mode, label_a, label_b))
                else:
                    skipped.append((mode, label_a, label_b))
            f.write("\n")

    return written, skipped


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Auto-discover latest baseline result files and run pairwise bootstrap CI "
            "over them, split per mode (docs / gold / answer)."
        )
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=os.path.join(REPO_ROOT, "results/scores_averitec_baseline/bootstrap_ci"),
        help="Where bootstrap_ci.py writes its CSV/report, and where pairs.txt is saved"
    )
    parser.add_argument(
        "--modes", type=str, default=",".join(DEFAULT_MODES),
        help='Comma- or space-separated list of modes to build pairs for, e.g. "docs,gold" or "docs gold answer"'
    )
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scores-file", type=str, default=None,
        help=(
            "Optional path to a scored_triples_<mode>.csv used to compute the "
            "AVeriTeC-Table-3 retrieval-quality proxy; forwarded to bootstrap_ci.py."
        )
    )
    parser.add_argument(
        "--min-retrieval-quality", type=float, default=0.0,
        help="Forwarded to bootstrap_ci.py (drop claims where q(claim) < this)"
    )
    args = parser.parse_args()

    requested_modes = [m for m in re.split(r"[,\s]+", args.modes) if m]
    for m in requested_modes:
        if m not in DEFAULT_MODES:
            parser.error(f"Unknown mode: {m}. Valid: {DEFAULT_MODES}")

    os.makedirs(args.output_dir, exist_ok=True)

    print("Discovering latest result files per mode:")
    per_mode_resolved: Dict[str, Dict[str, str]] = {}
    for mode in requested_modes:
        resolved, missing = resolve_for_mode(mode)
        per_mode_resolved[mode] = resolved
        print(f"\n  --- mode: {mode} ---")
        for label in BASELINE_DIR_CANDIDATES:
            if label in resolved:
                # Print just the tail of the path so the terminal doesn't
                # get flooded with a long absolute prefix.
                shortened = os.path.relpath(resolved[label], REPO_ROOT)
                print(f"    {label:<20} -> {shortened}")
            else:
                print(f"    {label:<20} -> MISSING ({missing[label][:80]}...)"
                      if len(missing[label]) > 80 else
                      f"    {label:<20} -> MISSING ({missing[label]})")

    pairs_path = os.path.join(args.output_dir, "pairs.txt")
    written, skipped = write_pairs_file(pairs_path, per_mode_resolved)

    print(f"\nWrote {len(written)} pair(s) to {pairs_path}")
    if written:
        by_mode = {}
        for mode, a, b in written:
            by_mode.setdefault(mode, []).append(f"{a} vs {b}")
        for mode, entries in by_mode.items():
            print(f"  {mode}: {len(entries)} pair(s)")
    if skipped:
        print(f"\nSkipped {len(skipped)} pair(s) due to missing baselines:")
        by_mode = {}
        for mode, a, b in skipped:
            by_mode.setdefault(mode, []).append(f"{a} vs {b}")
        for mode, entries in by_mode.items():
            print(f"  {mode}: {entries}")
    if not written:
        print("No pairs could be built (every pair is missing at least one side) -- nothing to run.")
        sys.exit(1)

    bootstrap_ci_script = os.path.join(SCRIPT_DIR, "bootstrap_ci.py")
    cmd = [
        sys.executable, bootstrap_ci_script,
        "--pairs", pairs_path,
        "--output-dir", args.output_dir,
        "--n-resamples", str(args.n_resamples),
        "--seed", str(args.seed),
    ]
    if args.scores_file:
        cmd += ["--scores-file", args.scores_file]
    if args.min_retrieval_quality > 0.0:
        cmd += ["--min-retrieval-quality", str(args.min_retrieval_quality)]
    print("\nRunning:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
