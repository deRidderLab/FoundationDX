#!/usr/bin/env python3
"""Plot Reactome-annotated genes by their rank among the neighbors of STAT1."""

from importlib import import_module

run_geometry_panel = import_module("1e").run_geometry_panel

import matplotlib.pyplot as plt
import numpy as np
from fdx_m1000_576k_study.pathway_geometry import ANCHOR
from fdx_m1000_576k_study.plot_learned_biology import BLUE, GRAY, style_axis


def rank_values(data):
    keep = data["anchor_genes"] != ANCHOR
    genes = data["anchor_genes"][keep]
    members = data["anchor_members"][keep]
    scores = data["anchor_similarity"][:, keep]
    ranks = np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1) + 1

    return {"genes": genes.tolist(), "members": members.tolist(), "ranks": ranks.tolist()}


def draw_ranks(ax, data, epoch_label, compact=False):
    genes, members, ranks = (np.asarray(data[key]) for key in ("genes", "members", "ranks"))
    ax.scatter(*ranks[:, ~members], s=.85 if compact else 3, c="#AEB9C4", alpha=.15, linewidths=0, rasterized=True)
    ax.scatter(*ranks[:, members], s=2.8 if compact else 12, c=BLUE, alpha=.56, linewidths=0)
    ax.axhspan(.8, 20.5, color="#EAF3FA", zorder=0)
    ax.axhline(20.5, color=BLUE, lw=.75, alpha=.55)
    ax.axvline(20.5, color=GRAY, lw=.75, ls=":")
    ax.plot([1, len(genes)], [1, len(genes)], ls="--", color=GRAY, lw=.75)
    locations = ((.12, .90), (.40, .67), (.73, .61)) if compact else ((.29, .78), (.54, .70), (.76, .65))
    for gene, location in zip(("IFNAR2", "IRF9", "JAK1"), locations, strict=True):
        index = np.flatnonzero(genes == gene).item()
        ax.scatter(*ranks[:, index], color=BLUE, edgecolor="white", s=12 if compact else 30, lw=.5, zorder=4)
        ax.annotate(gene, ranks[:, index], xytext=location, textcoords="axes fraction",
                    color=BLUE, fontsize=7 if compact else 8.5, weight="bold",
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=.65))
    ax.set(xscale="log", yscale="log", xlim=(.82, len(genes) * 1.1),
           ylim=(len(genes) * 1.1, .82), box_aspect=1)
    ticks = [1, 10, 100, 1000, 10000]
    labels = ["1", "10", "100", "1k", "10k"]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.minorticks_off()
    ax.set_xlabel("Epoch 0 neighbor rank")
    ax.set_ylabel(f"{epoch_label} neighbor rank")
    style_axis(ax, grid_axis="both")


def draw_panel(data, epoch_label):
    fig = plt.figure(figsize=(5.4, 5.6))
    ax = fig.add_axes([.138, .118, .818, .72])
    fig.text(.007, .943, "f", fontsize=16, weight="bold")
    fig.text(.05, .943, f"The gene neighborhood of {ANCHOR}", fontsize=16, weight="bold")
    fig.text(.05, .908, "Reactome-annotated genes ranked by mean token cosine similarity",
             fontsize=9.5, color=GRAY)
    draw_ranks(ax, data, epoch_label)
    ax.set_title("Change in neighbor rank", loc="left", fontsize=10.5, weight="bold", pad=10)
    return fig


if __name__ == "__main__":
    run_geometry_panel("1f", draw_panel, __doc__, rank_values)
