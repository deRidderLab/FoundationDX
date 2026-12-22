#!/usr/bin/env python3
"""Compare Reactome same-pathway neighbor counts above chance across checkpoints."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import figure_type
from threadpoolctl import threadpool_limits

FIGURE_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = FIGURE_ROOT.parent / "probes" / "m1000_trajectory"
STUDY = "fdx_m1000_576k_study"
EXPORTS = TRAJECTORY / "results" / "exports" / "576k"
sys.path.insert(0, str(TRAJECTORY / "code"))

from fdx_m1000_576k_study import plot_pathway_geometry as geometry
from fdx_m1000_576k_study.plot_learned_biology import BLUE, GRAY, INK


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


def checkpoint_scatter(ax, data, epoch_label, compact=False):
    initial, trained = np.asarray(data["excess"])
    limits = (-.20, max(initial.max(), trained.max()) * 1.18)
    ax.plot(limits, limits, ls="--", lw=.9, color=GRAY)
    ax.scatter(initial, trained, s=4 if compact else 10, c="#95ACC3", alpha=.54, linewidths=0)
    ax.set_xscale("symlog", linthresh=.1)
    ax.set_yscale("symlog", linthresh=.1)
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ticks = [-.1, 0, .1, 1, 10]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_xlabel("Excess neighbors, epoch 0")
    ax.set_ylabel(f"Excess neighbors, {epoch_label.lower()}")
    geometry.style_axis(ax, grid_axis="both")
    increased = np.count_nonzero(trained > initial)
    summary = f"{increased} of {len(initial)} pathways increased"
    ax.text(.5 if compact else 0, 1.025, summary, transform=ax.transAxes,
            ha="center" if compact else "left", va="bottom", fontsize=7, color=BLUE)


def draw_panel(data, epoch_label):
    fig, ax = plt.subplots(figsize=(5.4, 5.6))
    fig.subplots_adjust(left=.15, right=.96, top=.83, bottom=.12)
    fig.text(.01, .94, "C   Reactome pathway neighborhoods", fontsize=13, weight="bold")
    fig.text(.01, .89, "Same-pathway matches above chance among 20 nearest genes", fontsize=8.6)
    checkpoint_scatter(ax, data, epoch_label)
    return fig


def run_geometry_panel(panel, draw, description, extract=geometry_values, *, table_id="1c"):
    """Render one panel from the paired geometry export shared by panels 1C through 1E."""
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

    data = plot_input(table_id, prepare)
    best_step = data["best_step"]
    style = {"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
             "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK, "pdf.fonttype": 42}
    with plt.rc_context({**style, **figure_type.MPL}):
        fig = draw(data, data["epoch_label"])
        try:
            if args.check:
                print(f"{panel}: checked {len(fig.axes)} axes from steps 0 and {best_step:,}")
                return
            pdf.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=f".{panel}-", dir=pdf.parent) as tmp:
                staged = Path(tmp) / pdf.name
                figure_type.format_mpl(fig, standalone=True)
                fig.savefig(staged, dpi=220, metadata={"CreationDate": None, "ModDate": None})
                figure_type.finish_panel(staged, panel[-1].upper(), mpl=True)
                staged.replace(pdf)
            print(f"Wrote {pdf}")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    run_geometry_panel("1c", draw_panel, __doc__)
