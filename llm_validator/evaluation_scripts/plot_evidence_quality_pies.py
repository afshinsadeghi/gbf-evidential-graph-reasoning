#!/usr/bin/env python3
"""
plot_evidence_quality_pies.py

Introduction figure of the H-GBF paper (fig:evidence_pies): evidence quality
per benchmark, drawn as thin ring (donut) charts, one column wide.

  Row 1  share of matched triples with no polarity (E_i = 0)
  Row 2  share of REFUTED claims whose majority retrieved polarity supports
         the claim (misleading evidence)

Values are the "Neutral" and "Misleading claims / REJ" columns of
Table tab:evidence_quality (main.tex). Update VALUES if that table changes.

Usage:
    python evaluation_scripts/plot_evidence_quality_pies.py \
        --out evaluation_scripts/figures/evidence_quality_pies.pdf
    # copy the PDF to <paper>/images/ for LaTeX

Writes the PDF plus a PNG preview next to it. Requires matplotlib only.
"""
from __future__ import annotations
import argparse, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCHMARKS = ["Gold", "Answer", "Docs", "PubHealth"]
VALUES = {
    "neutral":    [85.1, 59.1, 91.6, 62.7],   # Table 2, Neutral triples (%)
    "misleading": [34.6, 18.1, 33.5, 49.7],   # Table 2, Misleading claims REJ (%)
}
# Palette taken from Figure 1 (images/evidence_fusion_figure3.pdf):
# neutral = slate border of the NEUTRAL box, misleading = REFUTES red.
ROWS = [
    ("neutral",    "Neutral\nmatched triples",     "#8993a5"),
    ("misleading", "Misleading\nrefuted claims",   "#d94a4a"),
]
REST = "#e9ecf1"
TEXT = "#1f2937"


def draw(out: str, width_in: float = 3.25, ring: float = 0.30) -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 7, "text.color": TEXT,
    })
    n_cols = len(BENCHMARKS)
    fig, axes = plt.subplots(len(ROWS), n_cols,
                             figsize=(width_in, 0.36 * width_in + 0.25))
    for r, (key, label, color) in enumerate(ROWS):
        for c, v in enumerate(VALUES[key]):
            ax = axes[r, c]
            ax.pie([v, 100 - v], colors=[color, REST], startangle=90,
                   counterclock=False, radius=1.0,
                   wedgeprops=dict(width=ring, linewidth=0.8, edgecolor="white"))
            ax.text(0, 0, f"{v:.1f}%", ha="center", va="center",
                    fontsize=6.5, color=TEXT)
            ax.set_aspect("equal")
            ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08)
            if r == 0:
                ax.set_title(BENCHMARKS[c], fontsize=7, pad=1.5, color=TEXT)
        axes[r, 0].text(-1.32, 0, label, ha="right", va="center",
                        fontsize=6.5, color=color, linespacing=1.05)
    plt.subplots_adjust(left=0.22, right=0.995, top=0.88, bottom=0.02,
                        wspace=0.06, hspace=0.12)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.015)
    png = os.path.splitext(out)[0] + ".png"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print("wrote", out, "and", png)


def draw_row(out: str, width_in: float = 6.3, ring: float = 0.30) -> None:
    """All eight rings in one row (figure* across both columns).

    Two groups of four rings, each with a coloured group label above and
    the benchmark name below every ring.
    """
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "text.color": TEXT,
    })
    n = len(BENCHMARKS)
    gap = 0.55                                     # spacer between groups
    ratios = [1] * n + [gap] + [1] * n
    fig = plt.figure(figsize=(width_in, 1.12))
    gs = fig.add_gridspec(1, 2 * n + 1, width_ratios=ratios,
                          left=0.005, right=0.995, top=0.80, bottom=0.17,
                          wspace=0.08)
    for g, (key, label, color) in enumerate(ROWS):
        axes = []
        for c, v in enumerate(VALUES[key]):
            ax = fig.add_subplot(gs[0, c + g * (n + 1)])
            ax.pie([v, 100 - v], colors=[color, REST], startangle=90,
                   counterclock=False, radius=1.0,
                   wedgeprops=dict(width=ring, linewidth=0.8, edgecolor="white"))
            ax.text(0, 0, f"{v:.1f}%", ha="center", va="center",
                    fontsize=7.5, color=TEXT)
            ax.text(0, -1.32, BENCHMARKS[c], ha="center", va="center",
                    fontsize=7.5, color=TEXT)
            ax.set_aspect("equal")
            ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08)
            axes.append(ax)
        x0 = axes[0].get_position().x0
        x1 = axes[-1].get_position().x1
        fig.text((x0 + x1) / 2, 0.94, label.replace("\n", " "),
                 ha="center", va="center", fontsize=8.5, color=color)
        fig.add_artist(plt.Line2D([x0 + 0.01, x1 - 0.01], [0.87, 0.87],
                                  color=color, linewidth=0.6, alpha=0.6))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.015)
    png = os.path.splitext(out)[0] + ".png"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print("wrote", out, "and", png)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layout", choices=["row", "grid"], default="row",
                    help="row: one full-width row (figure*); grid: 2x4 single column")
    ap.add_argument("--out", default=None,
                    help="default: evaluation_scripts/figures/evidence_quality_pies[_row].pdf")
    ap.add_argument("--width", type=float, default=None,
                    help="figure width in inches (row 6.3, grid 3.25)")
    ap.add_argument("--ring", type=float, default=0.30, help="ring thickness (0-1)")
    a = ap.parse_args()
    if a.layout == "row":
        draw_row(a.out or "evaluation_scripts/figures/evidence_quality_pies_row.pdf",
                 a.width or 6.3, a.ring)
    else:
        draw(a.out or "evaluation_scripts/figures/evidence_quality_pies.pdf",
             a.width or 3.25, a.ring)


if __name__ == "__main__":
    main()
