#!/usr/bin/env python3
"""
plot_accuracy_vs_lambda.py
--------------------------

Turn a sweep_summary_<timestamp>.csv (produced by sweep_retrieval_quality.py)
into an accuracy-vs-λ figure — one line per method within each (reference,
method-pair) group. Also produces a companion macro-F1-vs-λ figure. Nothing
else moves; this is a strictly-plotting script (no CI recomputation).

The figures directly answer the reviewer question "does the reasoning
method's accuracy come from good retrieval or good reasoning?" — because
higher λ = only claims where retrieval demonstrably surfaced decidable
evidence, so a method that keeps winning as λ rises is being carried by
reasoning, not by retrieval luck.

Usage:
    python3 plot_accuracy_vs_lambda.py \
        --sweep-csv results/scores_averitec_baseline/retrieval_quality_sweep/sweep_summary_20260711_131349.csv \
        --output-dir results/scores_averitec_baseline/retrieval_quality_sweep

Output:
    <output-dir>/accuracy_vs_lambda_<references...>_<timestamp>.png
    <output-dir>/macroF1_vs_lambda_<references...>_<timestamp>.png

One figure per reference (`vs_answer`, `vs_human`) containing all methods
that appear in the sweep, each with its own line.
"""
import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple


# Fixed colours per baseline label so figures across sweeps stay visually
# consistent (same as compare_fusion_baselines.py's palette).
COLOUR_BY_METHOD = {
    "GBF":                 "#1baf7a",  # aqua — the paper's headline method
    "Bayesian":            "#e34948",  # coral
    "LLM-as-judge":        "#eda100",  # amber
    "Dempster":            "#4a3aa7",  # indigo
    "GBF-no-discount":     "#e87ba4",  # rose
    "Vanilla-LLM (no KG)": "#008300",  # green
    # Fallback palette for any other method labels that show up
}
FALLBACK_PALETTE = [
    "#2a78d6", "#eb6834", "#7f5539", "#a4243b", "#556270", "#c0b9b0",
]


def load_sweep_rows(path: str) -> List[Dict]:
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _colour_for(label: str, assigned: Dict[str, str]) -> str:
    if label in COLOUR_BY_METHOD:
        return COLOUR_BY_METHOD[label]
    if label in assigned:
        return assigned[label]
    idx = len(assigned)
    c = FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)]
    assigned[label] = c
    return c


def _method_points_by_reference(
    rows: List[Dict],
    metric_col: str,
) -> Dict[str, Dict[str, List[Tuple[float, float, int]]]]:
    """
    Reshape the sweep rows into
        { reference: { method_label: [(λ, metric, n_kept), ...] } }

    metric_col is a column name inside the sweep summary CSV (either
    accuracy or macro-F1 style).
    """
    out: Dict[str, Dict[str, List[Tuple[float, float, int]]]] = defaultdict(lambda: defaultdict(list))

    for r in rows:
        ref = r["reference"]
        try:
            lam = float(r["lambda"])
            n_kept = int(r["n_after_filter"] or 0)
        except (TypeError, ValueError):
            continue

        # Method A and method B each contribute one point at this λ.
        for label_key, metric_key in (("label_a", metric_col + "_a"), ("label_b", metric_col + "_b")):
            label = r.get(label_key)
            v = r.get(metric_key)
            if label is None or v is None or v == "":
                continue
            try:
                val = float(v)
            except ValueError:
                continue
            out[ref][label].append((lam, val, n_kept))

    # Deduplicate (a method can appear in multiple pairs) and sort by λ.
    for ref, methods in out.items():
        for label, points in methods.items():
            uniq: Dict[float, Tuple[float, int]] = {}
            for lam, val, n in points:
                # First occurrence wins; later duplicates should agree anyway
                uniq.setdefault(lam, (val, n))
            methods[label] = sorted(
                ((lam, val, n) for lam, (val, n) in uniq.items()),
                key=lambda t: t[0],
            )
    return out


def _plot_one_reference(
    reference: str,
    methods: Dict[str, List[Tuple[float, float, int]]],
    ylabel: str,
    y_is_percent: bool,
    y_convert_from_fraction: bool,
    title_prefix: str,
    output_path: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    assigned_colours: Dict[str, str] = {}

    # Consistent method order: paper-favourite methods first, then alphabetical
    preferred_order = ["GBF", "Vanilla-LLM (no KG)", "LLM-as-judge", "Bayesian", "Dempster", "GBF-no-discount"]
    sorted_labels = [m for m in preferred_order if m in methods] + \
                    sorted(m for m in methods if m not in preferred_order)

    for label in sorted_labels:
        points = methods[label]
        if not points:
            continue
        lam_xs = [p[0] for p in points]
        raw_ys = [p[1] for p in points]
        if y_convert_from_fraction:
            ys = [y * 100 for y in raw_ys]
        else:
            ys = raw_ys
        colour = _colour_for(label, assigned_colours)
        ax.plot(
            lam_xs, ys,
            marker='o', markersize=6, linewidth=2,
            color=colour, label=label,
        )
        # Small annotations of n_kept above each point (so a reader can tell
        # a 50%-at-λ=0.35 number is over only 12 claims, not 84).
        for x, y, n in [(p[0], (p[1] * 100 if y_convert_from_fraction else p[1]), p[2]) for p in points]:
            ax.annotate(
                f"n={n}",
                xy=(x, y), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=7, color="#52514e",
            )

    ax.set_xlabel("Retrieval-quality threshold  λ  =  min q(claim),   q = max_t (|E|/2) * W",
                  fontsize=10)
    ax.set_ylabel(ylabel + ("  (%)" if y_is_percent else ""), fontsize=10)
    ax.set_title(f"{title_prefix} vs retrieval-quality threshold — reference: {reference}",
                 fontsize=11)
    if y_is_percent:
        ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e5e4e0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot accuracy and macro-F1 vs retrieval-quality threshold λ from a sweep summary CSV"
    )
    parser.add_argument(
        "--sweep-csv", type=str, required=True,
        help="sweep_summary_<timestamp>.csv produced by sweep_retrieval_quality.py"
    )
    parser.add_argument(
        "--output-dir", type=str, required=True,
        help="Where to write the PNG figures"
    )
    args = parser.parse_args()

    rows = load_sweep_rows(args.sweep_csv)
    if not rows:
        parser.error(f"No rows read from {args.sweep_csv}")

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # --- Accuracy figure(s) --------------------------------------------
    # The sweep CSV stores accuracies as acc_a_pct / acc_b_pct (already in
    # percent), so we reshape those two columns directly.
    acc_by_ref = _reshape_column_pair(rows, "acc_a_pct", "acc_b_pct")

    ref_slug = "_".join(sorted(acc_by_ref.keys()))
    for reference, methods in acc_by_ref.items():
        acc_path = os.path.join(
            args.output_dir, f"accuracy_vs_lambda_{reference}_{timestamp}.png"
        )
        _plot_one_reference(
            reference, methods,
            ylabel="Accuracy",
            y_is_percent=True,
            y_convert_from_fraction=False,   # already in %
            title_prefix="Accuracy",
            output_path=acc_path,
        )
        print(f"Wrote {acc_path}")

    # --- Macro-F1 figure(s) --------------------------------------------
    f1_by_ref = _reshape_column_pair(rows, "macroF1_a", "macroF1_b")
    for reference, methods in f1_by_ref.items():
        f1_path = os.path.join(
            args.output_dir, f"macroF1_vs_lambda_{reference}_{timestamp}.png"
        )
        _plot_one_reference(
            reference, methods,
            ylabel="Macro-F1",
            y_is_percent=True,
            y_convert_from_fraction=True,    # stored as fraction in [0,1]
            title_prefix="Macro-F1",
            output_path=f1_path,
        )
        print(f"Wrote {f1_path}")


def _reshape_column_pair(
    rows: List[Dict],
    col_a: str,
    col_b: str,
) -> Dict[str, Dict[str, List[Tuple[float, float, int]]]]:
    """
    Reshape sweep rows for a specific pair of columns (one for method A,
    one for method B) — dedupes methods that appear in multiple pairs.
    """
    out: Dict[str, Dict[str, List[Tuple[float, float, int]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ref = r.get("reference")
        try:
            lam = float(r.get("lambda", ""))
            n_kept = int(r.get("n_after_filter") or 0)
        except (TypeError, ValueError):
            continue

        for label_key, val_key in (("label_a", col_a), ("label_b", col_b)):
            label = r.get(label_key)
            raw = r.get(val_key)
            if label is None or raw in (None, ""):
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            out[ref][label].append((lam, val, n_kept))

    for ref, methods in out.items():
        for label, points in methods.items():
            uniq: Dict[float, Tuple[float, int]] = {}
            for lam, val, n in points:
                uniq.setdefault(lam, (val, n))
            methods[label] = sorted(
                ((lam, val, n) for lam, (val, n) in uniq.items()),
                key=lambda t: t[0],
            )
    return out


if __name__ == "__main__":
    main()
