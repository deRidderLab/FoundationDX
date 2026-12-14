#!/usr/bin/env python3
"""Plot gene-token geometry and Reactome neighborhood recovery at the two checkpoints."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from threadpoolctl import threadpool_limits

FIGURE_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = FIGURE_ROOT.parent / "probes" / "m1000_trajectory"
STUDY = "fdx_m1000_576k_study"
EXPORTS = TRAJECTORY / "results" / "exports" / "576k"
sys.path.insert(0, str(TRAJECTORY / "code"))

from fdx_m1000_576k_study import plot_pathway_geometry as geometry
from fdx_m1000_576k_study.plot_learned_biology import BLUE, GRAY, GRID, INK


def geometry_values(data):
    similarities = data["similarities"]
    coordinates = geometry.align_maps(np.stack([
        geometry.project_tsne(geometry.similarity_distances(matrix)) for matrix in similarities
    ]))
    rates = [geometry.same_pathway_neighbor_rate(matrix) for matrix in similarities]
    pathway_data = [geometry.pathway_values(TRAJECTORY / "results" / "by_step" / f"step_{step:06d}" / "p12")
                    for step in data["steps"]]
    if pathway_data[0][0] != pathway_data[1][0]:
        raise ValueError("Reactome pathways differ between checkpoints")
    return {"coordinates": coordinates.tolist(), "rates": rates, "pathways": pathway_data[0][0],
            "excess": [values.mean(axis=0).tolist() for _, values in pathway_data]}


def draw_gene_map(ax, points, size=27, edge=.4):
    radius = 1.07 * np.max(np.abs(points))
    for group in reversed(range(len(geometry.GROUPS))):
        block = points[group * geometry.GENES_PER_GROUP:(group + 1) * geometry.GENES_PER_GROUP]
        ax.scatter(*block.T, s=size, c=geometry.COLORS[group], marker=geometry.MARKERS[group],
                   alpha=.87, edgecolors="white", linewidth=edge)
    ax.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal", xticks=[], yticks=[])


def checkpoint_scatter(ax, data, epoch_label, highlights, compact=False):
    initial, trained = np.asarray(data["excess"])
    limits = (-.20, max(initial.max(), trained.max()) * 1.18)
    ax.plot(limits, limits, ls="--", lw=.9, color=GRAY)
    ax.scatter(initial, trained, s=2.3 if compact else 10, c="#95ACC3", alpha=.54, linewidths=0)
    for accession, color, marker in highlights:
        i = data["pathways"].index(accession)
        ax.scatter(initial[i], trained[i], s=17 if compact else 52, c=color, marker=marker, edgecolors="white", lw=.7, zorder=3)
    ax.set_xscale("symlog", linthresh=.1)
    ax.set_yscale("symlog", linthresh=.1)
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ticks = [-.1, 0, .1, 1, 10]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_xlabel("Epoch 0" if compact else "Epoch 0 excess neighbors")
    ax.set_ylabel(epoch_label if compact else f"{epoch_label} excess neighbors")
    geometry.style_axis(ax, grid_axis="both")
    increased = np.count_nonzero(trained > initial)
    summary = f"{increased}/{len(initial)} increased" if compact else f"{increased} of {len(initial)} increased"
    ax.text(.5 if compact else 0, 1.025, summary, transform=ax.transAxes,
            ha="center" if compact else "left", va="bottom", fontsize=7 if compact else 9,
            weight="bold", color=BLUE)


def draw_panel(data, epoch_label):
    coordinates, rates = np.asarray(data["coordinates"], dtype=np.float32), data["rates"]
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 4.55))
    fig.subplots_adjust(left=.055, right=.974, top=.75, bottom=.19, wspace=.30)
    fig.text(.015, .93, "e", fontsize=16, weight="bold")
    fig.text(.055, .93, "Gene token geometry across pretraining", fontsize=16, weight="bold")
    handles = [
        Line2D([], [], marker=marker, color=color, ls="none", markersize=6, label=label)
        for label, color, marker in zip(geometry.GROUPS, geometry.COLORS, geometry.MARKERS, strict=True)
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.045, .88), ncol=len(handles),
               frameon=False, columnspacing=1.35, handletextpad=.4)
    for ax, points, rate, title in zip(axes[:2], coordinates, rates, ("Epoch 0", epoch_label), strict=True):
        draw_gene_map(ax, points)
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=8)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.text(.5, -.083, f"{rate:.1%} same-pathway among top {geometry.PATHWAY_NEIGHBOR_COUNT}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.8, weight="bold", color=BLUE)

    highlights = zip(geometry.SELECTED, geometry.COLORS[:-1], geometry.MARKERS[:-1], strict=True)
    axes[2].set_title("All Reactome pathways", loc="left", weight="bold", fontsize=11, pad=19)
    checkpoint_scatter(axes[2], data, epoch_label, highlights)
    return fig


def run_geometry_panel(panel, draw, description, extract=geometry_values):
    """Render one panel from the paired geometry export shared by Figures 1e and 1f."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--check", action="store_true", help="Build and check the plot without writing the PDF.")
    parser.add_argument("--output", type=Path, default=FIGURE_ROOT / "figures" / f"{panel}.pdf",
                        help="Output PDF path.")
    args = parser.parse_args()
    pdf = args.output
    if pdf.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF path")
    from plot_inputs import plot_input
    def prepare():
        best_step = json.loads((EXPORTS / "results.json").read_text())["training"]["best_step"]
        settings = json.loads((TRAJECTORY / "code" / STUDY / "plan.json").read_text())["settings"]
        with np.load(EXPORTS / "pathway_geometry.npz") as data, threadpool_limits(limits=1):
            if tuple(data["pathways"]) != geometry.SELECTED or tuple(data["steps"]) != (0, best_step):
                raise ValueError("Unexpected pathways or checkpoints in the paired geometry export")
            return dict(extract(data), epoch_label=f"Epoch {best_step / settings['steps_per_epoch']:g}",
                        best_step=int(best_step))

    data = plot_input(panel, prepare)
    best_step = data["best_step"]
    style = {"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
             "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig = draw(data, data["epoch_label"])
        try:
            if args.check:
                print(f"{panel}: checked {len(fig.axes)} axes from steps 0 and {best_step:,}")
                return
            pdf.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=f".{panel}-", dir=pdf.parent) as tmp:
                staged = Path(tmp) / pdf.name
                fig.savefig(staged, dpi=220, metadata={"CreationDate": None, "ModDate": None})
                staged.replace(pdf)
            print(f"Wrote {pdf}")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    run_geometry_panel("1e", draw_panel, __doc__)
