#!/usr/bin/env python3
"""
Recompute accuracy / kg_helps metrics directly from stored kg_comparison_result_*.csv
files (independent of whatever the accompanying kg_comparison_stats_*.txt says, which
may predate a fix), compare across whichever fusion-method baselines (dst/bayesian/
llm_direct/...) actually have results on disk, and save a comparison CSV + text
report + bar charts.

Does not import kg_comparison_verifier.py or call any LLM — it only reads files
already written by a previous `run_experiment` run.

Usage:
    python3 compare_fusion_baselines.py --parent-dir results/scores_averitec_v2
    python3 compare_fusion_baselines.py --results-dir results/scores_averitec_v2/gpt_bayesian \
                                         --results-dir results/scores_averitec_v2/gpt_dst_rerun
"""
import argparse
import csv
import os
import re
from datetime import datetime

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

RESULT_FILENAME_RE = re.compile(r'^kg_comparison_result_(docs|gold|answer)_(.+)_(\d{8}_\d{6})$')

# Fixed-order categorical palette (validated colorblind-safe; see dataviz skill).
# Assigned by role, never cycled: identity is fixed across every chart in this script.
WITHOUT_KG_COLOR = "#2a78d6"  # slot 1, blue
WITH_KG_COLOR    = "#1baf7a"  # slot 2, aqua
BASELINE_PALETTE = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]

# Known fusion-method baselines this pipeline can produce — used only to report
# which ones were *not* found on disk, never to filter what gets included.
KNOWN_FUSION_METHODS = ["dst", "bayesian", "llm_direct", "dempster", "dst_no_discount"]

# Verdict labels emitted by the pipeline. Used for per-class breakdown.
VERDICT_LABELS = {
    "CONFIRMED": "confirmed_pct",
    "REJECTED": "rejected_pct",
    "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE": "nei_pct",
}


def parse_bool(value):
    return str(value).strip().lower() == "true"


def find_latest_result_files(directory):
    """
    {(mode, fusion_method): (path, timestamp)} for the newest run of each
    (mode, fusion_method) combo found directly inside `directory`.
    """
    latest = {}
    for name in os.listdir(directory):
        if not name.endswith(".csv"):
            continue
        match = RESULT_FILENAME_RE.match(name[:-4])
        if not match:
            continue
        mode, fusion_method, timestamp = match.groups()
        key = (mode, fusion_method)
        if key not in latest or timestamp > latest[key][1]:
            latest[key] = (os.path.join(directory, name), timestamp)
    return latest


def load_skipped_count(directory, mode, fusion_method, timestamp):
    skipped_path = os.path.join(directory, f"kg_comparison_skipped_{mode}_{fusion_method}_{timestamp}.csv")
    if not os.path.exists(skipped_path):
        return None  # legacy run, predates the skipped-claims CSV
    with open(skipped_path, newline='') as f:
        return sum(1 for _ in csv.DictReader(f))


def compute_metrics(csv_path):
    """Recompute accuracy/kg_helps rates directly from a kg_comparison_result_*.csv."""
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    # Current-pipeline runs never write ERROR-verdict rows into results at all (they're
    # excluded into a separate skipped-claims CSV instead) -- but some files on disk
    # predate that redesign and still have leftover ERROR rows mixed in. Excluding them
    # here matches the current pipeline's semantics and is a no-op for current-format files.
    n_before_filter = len(rows)
    rows = [r for r in rows if r.get("with_kg_verdict") != "ERROR" and r.get("without_kg_verdict") != "ERROR"]
    n_error_rows = n_before_filter - len(rows)
    if not rows:
        return None

    fieldnames = rows[0].keys()
    if "with_kg_vs_answer_is_correct" in fieldnames:
        schema = "current"
    elif "with_kg_LLM_is_correct" in fieldnames:
        schema = "legacy"
    else:
        return None

    def rate(column):
        values = [parse_bool(r[column]) for r in rows if r.get(column, "") != ""]
        pct = (sum(values) / len(values) * 100) if values else None
        return pct, len(values)

    metrics = {"n_evaluated": len(rows), "n_error_rows_excluded": n_error_rows, "schema": schema}

    if schema == "current":
        metrics["without_kg_vs_answer_pct"], _ = rate("without_kg_vs_answer_is_correct")
        metrics["with_kg_vs_answer_pct"], _ = rate("with_kg_vs_answer_is_correct")
        metrics["without_kg_vs_human_pct"], _ = rate("without_kg_vs_human_is_correct")
        metrics["with_kg_vs_human_pct"], metrics["n_with_human"] = rate("with_kg_vs_human_is_correct")
    else:  # legacy: with_kg_LLM_is_correct was compared against a blended human/answer verdict
        metrics["without_kg_vs_answer_pct"], _ = rate("without_kg_LLM_is_correct")
        metrics["with_kg_vs_answer_pct"], _ = rate("with_kg_LLM_is_correct")
        metrics["without_kg_vs_human_pct"] = None
        metrics["with_kg_vs_human_pct"] = None
        metrics["n_with_human"] = 0

    metrics["kg_helps_pct"], _ = rate("kg_helps")

    # Per-class verdict distribution over the with-KG verdict — makes the
    # "threshold-free NEI" property visible in the comparison table. For methods
    # that need a tuned threshold to emit NEI (bayesian, dempster), reviewers
    # can see the NEI rate is threshold-dependent; for DST/Yager, NEI arises
    # by argmax without tuning.
    n_verdicts = len(rows)
    if n_verdicts:
        counts = {label: 0 for label in VERDICT_LABELS}
        for r in rows:
            v = r.get("with_kg_verdict", "")
            if v in counts:
                counts[v] += 1
        for label, key in VERDICT_LABELS.items():
            metrics[key] = counts[label] / n_verdicts * 100
    else:
        for key in VERDICT_LABELS.values():
            metrics[key] = None

    return metrics


def collect_baselines(directories):
    baselines = []
    for directory in directories:
        if not os.path.isdir(directory):
            print(f"Skipping {directory}: not a directory")
            continue
        found = find_latest_result_files(directory)
        if not found:
            print(f"No kg_comparison_result_*.csv found in {directory} -- skipping")
            continue
        for (mode, fusion_method), (path, timestamp) in found.items():
            metrics = compute_metrics(path)
            if metrics is None:
                print(f"  {path}: empty or unrecognized schema, skipping")
                continue
            baselines.append({
                "label": os.path.basename(os.path.normpath(directory)),
                "directory": directory,
                "mode": mode,
                "fusion_method": fusion_method,
                "timestamp": timestamp,
                "source_file": path,
                "n_skipped": load_skipped_count(directory, mode, fusion_method, timestamp),
                **metrics,
            })
            print(f"Found {mode}/{fusion_method} in {directory} "
                  f"(run {timestamp}, {metrics['n_evaluated']} evaluated, schema={metrics['schema']})")
    return baselines


def fmt_pct(value):
    return f"{value:.2f}%" if value is not None else "N/A"


def write_comparison_csv(baselines, output_dir, timestamp):
    path = os.path.join(output_dir, f"baseline_comparison_{timestamp}.csv")
    fieldnames = [
        "label", "mode", "fusion_method", "run_timestamp", "n_evaluated",
        "n_error_rows_excluded", "n_skipped", "schema",
        "without_kg_vs_answer_pct", "with_kg_vs_answer_pct",
        "n_with_human", "without_kg_vs_human_pct", "with_kg_vs_human_pct",
        "kg_helps_pct",
        # Verdict distribution — surfaces the "threshold-free NEI" story
        "confirmed_pct", "rejected_pct", "nei_pct",
        "source_file",
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b in baselines:
            writer.writerow({
                "label": b["label"], "mode": b["mode"], "fusion_method": b["fusion_method"],
                "run_timestamp": b["timestamp"], "n_evaluated": b["n_evaluated"],
                "n_error_rows_excluded": b["n_error_rows_excluded"],
                "n_skipped": b["n_skipped"] if b["n_skipped"] is not None else "",
                "schema": b["schema"],
                "without_kg_vs_answer_pct": b["without_kg_vs_answer_pct"],
                "with_kg_vs_answer_pct": b["with_kg_vs_answer_pct"],
                "n_with_human": b["n_with_human"],
                "without_kg_vs_human_pct": b["without_kg_vs_human_pct"],
                "with_kg_vs_human_pct": b["with_kg_vs_human_pct"],
                "kg_helps_pct": b["kg_helps_pct"],
                "confirmed_pct": b.get("confirmed_pct"),
                "rejected_pct": b.get("rejected_pct"),
                "nei_pct": b.get("nei_pct"),
                "source_file": b["source_file"],
            })
    return path


def write_comparison_report(baselines, output_dir, timestamp):
    found_fusion_methods = {b["fusion_method"] for b in baselines}
    missing = [m for m in KNOWN_FUSION_METHODS if m not in found_fusion_methods]

    lines = [
        "BASELINE COMPARISON REPORT",
        "===========================",
        f"Generated: {timestamp}",
        f"Result sets found: {len(baselines)}",
        f"Fusion methods present: {sorted(found_fusion_methods) or 'none'}",
    ]
    if missing:
        lines.append(f"Known fusion methods NOT found on disk (excluded): {missing}")
    lines.append("")

    for b in sorted(baselines, key=lambda x: (x["fusion_method"], x["label"])):
        lines.append(f"--- {b['label']}  (mode={b['mode']}, fusion_method={b['fusion_method']}, run={b['timestamp']}) ---")
        lines.append(f"  Source: {b['source_file']}")
        lines.append(f"  Schema: {b['schema']}" + ("  (legacy: no separate human_verdict comparison)" if b["schema"] == "legacy" else ""))
        skipped_note = f"Skipped: {b['n_skipped']}" if b["n_skipped"] is not None else "Skipped: unknown (legacy run, no skipped CSV)"
        error_note = f"   ERROR rows excluded: {b['n_error_rows_excluded']}" if b["n_error_rows_excluded"] else ""
        lines.append(f"  Evaluated: {b['n_evaluated']}   {skipped_note}{error_note}")
        lines.append(f"  Accuracy vs. answer_verdict  -  WITHOUT KG: {fmt_pct(b['without_kg_vs_answer_pct'])}   WITH KG: {fmt_pct(b['with_kg_vs_answer_pct'])}")
        if b["n_with_human"]:
            lines.append(f"  Accuracy vs. human_verdict   -  WITHOUT KG: {fmt_pct(b['without_kg_vs_human_pct'])}   WITH KG: {fmt_pct(b['with_kg_vs_human_pct'])}  (n={b['n_with_human']})")
        else:
            lines.append("  Accuracy vs. human_verdict   -  N/A (no claims with a human label)")
        lines.append(f"  KG helps rate: {fmt_pct(b['kg_helps_pct'])}")
        lines.append(
            f"  Verdict distribution — CONFIRMED: {fmt_pct(b.get('confirmed_pct'))}   "
            f"REJECTED: {fmt_pct(b.get('rejected_pct'))}   "
            f"NEI: {fmt_pct(b.get('nei_pct'))}"
        )
        lines.append("")

    scored = [b for b in baselines if b["with_kg_vs_answer_pct"] is not None]
    if scored:
        best = max(scored, key=lambda b: b["with_kg_vs_answer_pct"])
        lines.append(f"Best WITH-KG accuracy vs. answer_verdict: {best['label']} ({best['fusion_method']}) "
                      f"at {fmt_pct(best['with_kg_vs_answer_pct'])}")
    scored_human = [b for b in baselines if b["with_kg_vs_human_pct"] is not None]
    if scored_human:
        best_human = max(scored_human, key=lambda b: b["with_kg_vs_human_pct"])
        lines.append(f"Best WITH-KG accuracy vs. human_verdict: {best_human['label']} ({best_human['fusion_method']}) "
                      f"at {fmt_pct(best_human['with_kg_vs_human_pct'])}")

    path = os.path.join(output_dir, f"baseline_comparison_{timestamp}.txt")
    with open(path, 'w') as f:
        f.write("\n".join(lines))
    return path


def _grouped_bar_panel(ax, baselines, without_col, with_col, title):
    x_labels = [f"{b['label']}\n({b['fusion_method']})" for b in baselines]
    x = range(len(baselines))
    width = 0.35

    without_vals = [b[without_col] if b[without_col] is not None else 0 for b in baselines]
    with_vals    = [b[with_col] if b[with_col] is not None else 0 for b in baselines]

    bars_without = ax.bar([i - width / 2 for i in x], without_vals, width, label="Without KG", color=WITHOUT_KG_COLOR)
    bars_with    = ax.bar([i + width / 2 for i in x], with_vals, width, label="With KG", color=WITH_KG_COLOR)

    for bars, vals, src_col in [(bars_without, without_vals, without_col), (bars_with, with_vals, with_col)]:
        for bar, val, b in zip(bars, vals, baselines):
            if b[src_col] is None:
                ax.text(bar.get_x() + bar.get_width() / 2, 1.5, "N/A", ha="center", va="bottom",
                        fontsize=8, color="#52514e", rotation=90)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1, f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e4e0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)


def make_accuracy_chart(baselines, output_dir, timestamp):
    if plt is None:
        print("matplotlib not available -- skipping charts")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(max(6, 2.2 * len(baselines)), 4.5))
    _grouped_bar_panel(axes[0], baselines, "without_kg_vs_answer_pct", "with_kg_vs_answer_pct",
                        "Accuracy vs. answer_verdict")
    _grouped_bar_panel(axes[1], baselines, "without_kg_vs_human_pct", "with_kg_vs_human_pct",
                        "Accuracy vs. human_verdict")
    fig.suptitle("Fusion-method baseline comparison", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(output_dir, f"baseline_comparison_accuracy_{timestamp}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_kg_helps_chart(baselines, output_dir, timestamp):
    if plt is None:
        return None
    fig, ax = plt.subplots(figsize=(max(5, 1.8 * len(baselines)), 4))
    x_labels = [f"{b['label']}\n({b['fusion_method']})" for b in baselines]
    vals = [b["kg_helps_pct"] if b["kg_helps_pct"] is not None else 0 for b in baselines]
    colors = [BASELINE_PALETTE[i % len(BASELINE_PALETTE)] for i in range(len(baselines))]

    bars = ax.bar(range(len(baselines)), vals, color=colors)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1, f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_title("KG helps rate (with-KG more accurate than without-KG)", fontsize=11)
    ax.set_ylabel("KG helps (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(baselines)))
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e4e0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()

    path = os.path.join(output_dir, f"baseline_comparison_kg_helps_{timestamp}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Compare fusion-method baselines from stored kg_comparison_result_*.csv files")
    parser.add_argument("--results-dir", action="append", dest="results_dirs", default=None,
                        help="A results directory to include (repeatable). Each should directly contain "
                             "kg_comparison_result_*.csv files written by run_experiment.")
    parser.add_argument("--parent-dir", type=str, default=None,
                        help="Scan every immediate subdirectory of this path for results "
                             "(used when --results-dir isn't given).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Where to write the comparison CSV/report/charts. "
                             "Defaults to --parent-dir, or the parent of the first --results-dir.")
    args = parser.parse_args()

    if args.results_dirs:
        directories = args.results_dirs
    elif args.parent_dir:
        directories = [
            os.path.join(args.parent_dir, name)
            for name in sorted(os.listdir(args.parent_dir))
            if os.path.isdir(os.path.join(args.parent_dir, name))
        ]
    else:
        parser.error("Provide --parent-dir or one or more --results-dir")
        return

    output_dir = args.output_dir or args.parent_dir or os.path.dirname(os.path.normpath(directories[0]))
    os.makedirs(output_dir, exist_ok=True)

    baselines = collect_baselines(directories)
    if not baselines:
        print("No usable kg_comparison_result_*.csv files found in any given directory.")
        return

    baselines.sort(key=lambda b: (b["fusion_method"], b["label"]))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = write_comparison_csv(baselines, output_dir, timestamp)
    report_path = write_comparison_report(baselines, output_dir, timestamp)
    accuracy_chart_path = make_accuracy_chart(baselines, output_dir, timestamp)
    kg_helps_chart_path = make_kg_helps_chart(baselines, output_dir, timestamp)

    print(f"\nComparison CSV saved to {csv_path}")
    print(f"Comparison report saved to {report_path}")
    if accuracy_chart_path:
        print(f"Accuracy chart saved to {accuracy_chart_path}")
    if kg_helps_chart_path:
        print(f"KG-helps chart saved to {kg_helps_chart_path}")


if __name__ == "__main__":
    main()
