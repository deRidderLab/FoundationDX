#!/usr/bin/env python3
"""Plot same-CMS-subtype neighbors in TCGA colon cancer across FoundationDX encoder pretraining."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

FIGURE_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = FIGURE_ROOT.parent / "probes/m1000_trajectory"
STUDY_CODE = TRAJECTORY / "code/fdx_m1000_576k_study"
EXPORTS = TRAJECTORY / "results/exports/576k"
OUTPUT = FIGURE_ROOT / "figures/supp4.pdf"

sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY_CODE.parent))
from fdx_m1000_576k_study.paper_biology import read_json
from fdx_m1000_576k_study.plot_learned_biology import (
    CHECKPOINT_STYLES, GRAY, INK, cms_values, legend, style_axis,
)


def prepare_values():
    best_step = read_json(EXPORTS / "results.json")["training"]["best_step"]
    steps_per_epoch = read_json(STUDY_CODE / "plan.json")["settings"]["steps_per_epoch"]
    labels = ("Epoch 0", f"Best checkpoint (epoch {best_step / steps_per_epoch:g})")
    folders = [TRAJECTORY / "results/by_step" / f"step_{step:06d}/p12" for step in (0, best_step)]
    scores, _ = cms_values(folders)
    return {"labels": labels, "scores": scores.tolist()}


def draw_panel():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK, "pdf.fonttype": 42,
    })
    from plot_inputs import plot_input
    data = plot_input("supp4", prepare_values)
    labels, scores = data["labels"], np.asarray(data["scores"])
    fig, ax = plt.subplots(figsize=(9.4, 4.1))
    fig.subplots_adjust(left=.235, right=.975, bottom=.20, top=.75)
    fig.text(.045, .94, "Molecular subtype neighborhoods in colon cancer", fontsize=16, weight="bold")
    legend(fig, labels, CHECKPOINT_STYLES, left=.035, columns=2)

    y = np.array([4.2, 3.2, 2.2, 1.2, 0])
    ax.axhspan(-.47, .47, color="#EAF1F7", zorder=0)
    ax.hlines(y, scores[0], scores[1], color="#A8B9CA", lw=1.5)
    for score, style in zip(scores, CHECKPOINT_STYLES):
        ax.plot(score, y, linestyle="none", markersize=6.5, zorder=3, **style)
    for score, style in zip(scores[:, -1], CHECKPOINT_STYLES):
        ax.text(score, .22, f"{score:.0%}", ha="center", va="bottom",
                fontsize=8.5, weight="bold", color=style["color"])
    ax.set_yticks(y, ["CMS1 · Immune", "CMS2 · Canonical", "CMS3 · Metabolic",
                     "CMS4 · Mesenchymal", "Mean across subtypes"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(-.5, 4.72)
    ax.set_xlim(.1, .9)
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Same-subtype neighbors among the 10 nearest", labelpad=9)
    style_axis(ax)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Output PDF path")
    args = parser.parse_args()
    output = args.output
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF path")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure = draw_panel()
    try:
        with TemporaryDirectory(prefix=f".{output.stem}-", dir=output.parent) as work:
            staged = Path(work) / output.name
            figure.savefig(staged, format="pdf", dpi=220)
            staged.replace(output)
    finally:
        plt.close(figure)
