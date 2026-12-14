#!/usr/bin/env python3
"""Plot Reactome and KEGG gene partner retrieval across FoundationDX encoder pretraining."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

FIGURE_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = FIGURE_ROOT.parent / "probes/m1000_trajectory"
STUDY_CODE = TRAJECTORY / "code/fdx_m1000_576k_study"
EXPORTS = TRAJECTORY / "results/exports/576k"
OUTPUT = FIGURE_ROOT / "figures/supp3.pdf"

sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY_CODE.parent))
from fdx_m1000_576k_study.paper_biology import read_json
from fdx_m1000_576k_study.plot_learned_biology import BLUE, GRAY, INK, style_axis
from fdx_m1000_576k_study.plot_paper_biology import page_legend


def retrieval_curves(checkpoints):
    probe1 = read_json(EXPORTS / "paper_biology/probe1_retrieval_summary.json")
    if tuple(probe1["steps"]) != checkpoints:
        raise ValueError("The retrieval export uses different checkpoints")
    pathway_index = probe1["series"].index("same_pathway")
    series = {
        library: np.asarray(probe1["libraries"][library]["rates"])[:, pathway_index]
        for library in ("Reactome", "KEGG")
    }
    cutoffs = np.asarray(probe1["cutoffs"])
    for name, values in series.items():
        if (values.shape != (2, len(cutoffs)) or not np.isfinite(values).all()
                or (values < 0).any() or (values > 1).any() or (np.diff(values, axis=1) < -1e-12).any()):
            raise ValueError(f"Invalid retrieval curve for {name}")
    return cutoffs, series


def prepare_values():
    best_step = read_json(EXPORTS / "results.json")["training"]["best_step"]
    steps_per_epoch = read_json(STUDY_CODE / "plan.json")["settings"]["steps_per_epoch"]
    checkpoints = (0, best_step)
    cutoffs, series = retrieval_curves(checkpoints)
    return {"checkpoints": checkpoints, "steps_per_epoch": steps_per_epoch, "cutoffs": cutoffs.tolist(),
            "series": {k: v.tolist() for k, v in series.items()}}


def draw_panel():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.4, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK, "pdf.fonttype": 42,
    })
    from plot_inputs import plot_input
    data = plot_input("supp3", prepare_values)
    checkpoints, steps_per_epoch = data["checkpoints"], data["steps_per_epoch"]
    cutoffs = np.asarray(data["cutoffs"])
    series = {key: np.asarray(values) for key, values in data["series"].items()}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    fig.subplots_adjust(left=.11, right=.967, top=.737, bottom=.18, wspace=.30)
    fig.text(.044, .928, "Gene partner retrieval before and after pretraining", fontsize=16, weight="bold")
    colors = (GRAY, BLUE)
    markers = ("o", "o")
    handles = [
        Line2D([], [], color=color, marker=marker, ms=4.5, lw=1.6,
               mfc="white" if step == 0 else color, label=f"Epoch {step / steps_per_epoch:g}")
        for step, color, marker in zip(checkpoints, colors, markers)
    ]
    page_legend(fig, handles, y=.875)
    pathway_ymax = 1.07 * max(values.max() for values in series.values())
    for ax, (name, values) in zip(axes, series.items()):
        for i, (curve, color, marker) in enumerate(zip(values, colors, markers)):
            ax.plot(cutoffs, curve, color=color, lw=1.65, marker=marker, ms=4.2,
                    mfc="white" if i == 0 else color)
        ax.set_title(name, loc="left", fontsize=11.5, weight="bold", pad=8)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 20, 100, 500, 1000], ["1", "5", "20", "100", "500", "1k"])
        ax.set_xlim(.88, 1140)
        ax.minorticks_off()
        ax.set_ylim(0, pathway_ymax)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.axvline(20, color=GRAY, lw=.75, ls=":", alpha=.7)
        style_axis(ax, grid_axis="y")
    axes[0].set_ylabel("Partners retrieved")
    fig.supxlabel("Top k neighbors", y=.061, fontsize=9.4)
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
