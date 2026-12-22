#!/usr/bin/env python3
"""Compare all Reactome gene tokens and highlight five disjoint pathways."""

from importlib import import_module

shared = import_module("1c")
BLUE, GRAY = shared.BLUE, shared.GRAY

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
from fdx_m1000_576k_study.plot_learned_biology import GRID

TABLE_ID = "1d_gene_map"  # The historical table 1d.json contains the STAT1 ranks in 1E.
K = 5
# Used to check the annotation release and assign stable labels, after selection.
PATHWAYS = {
    "R-HSA-6798695": "Neutrophil degranulation",
    "R-HSA-381753": "Olfactory signaling",
    "R-HSA-72312": "rRNA processing",
    "R-HSA-9932444": "ATP-dependent chromatin remodelers",
    "R-HSA-5619102": "SLC transporter disorders",
}
BACKGROUND = len(PATHWAYS)
COLORS = ("#1565B2", "#DF6D12", "#007F65", "#844DA9", "#C22C56", "#ACACAC")
MARKERS = ("o", "s", "^", "D", "P", "o")


def select_pathways(genes):
    """Select by full mapped size, excluding any overlap with earlier choices."""
    axis = shared.TRAJECTORY.parent / "shared/data/axis_cohorts"
    with np.load(axis / "pathways.npz") as annotations:
        keep = annotations["collections"] == "Reactome"
        ids = [str(name).rsplit(":", 1)[1] for name in annotations["names"][keep]]
        membership = annotations["membership"][keep].astype(bool)
    eligible = membership.any(axis=0)
    symbols = np.asarray((axis / "gene_names.txt").read_text().splitlines())
    np.testing.assert_array_equal(symbols[eligible], genes)
    if len(set(ids)) != len(ids) or len(ids) != 835:
        raise ValueError("Unexpected Reactome annotation set")
    sizes = membership.sum(axis=1)
    groups = []
    labels = np.full(len(genes), BACKGROUND, dtype=np.int8)
    for i in sorted(range(len(ids)), key=lambda i: (-int(sizes[i]), ids[i])):
        members = membership[i, eligible]
        if (labels[members] != BACKGROUND).any():
            continue
        labels[members] = len(groups)
        groups.append(ids[i])
        if len(groups) == BACKGROUND:
            break
    if groups != list(PATHWAYS):
        raise ValueError(f"Unexpected disjoint pathways: {groups}")
    return groups, labels


def gene_map_values(reference):
    # Only the checkpoint and tumor identities and annotated gene order are shared
    # with the original geometry export. No sampled-gene coordinates enter this map.
    with np.load(shared.EXPORTS / "pathway_geometry_all.npz") as full:
        for key in ("steps", "checkpoint_hashes", "patient_rows"):
            np.testing.assert_array_equal(full[key], reference[key])
        genes = full["genes"]
        np.testing.assert_array_equal(genes, reference["anchor_genes"])
        groups, labels = select_pathways(genes)
        scores = full["cosine"]
        if (not np.isfinite(scores).all() or (np.diff(scores, axis=-1) > 0).any()
                or (scores[:, :, K - 1] == scores[:, :, K]).any()):
            raise ValueError("Expected ordered, finite similarities with a unique top-five boundary")
        return dict(genes=genes.tolist(), pathways=groups, labels=labels.tolist(),
                    coordinates=full["coordinates"].tolist(), nearest=full["nearest"][:, :, :K].tolist(),
                    checkpoint_hashes=full["checkpoint_hashes"].tolist(), tumors=len(full["patient_rows"]))


def map_values(data):
    """Count matches in token space. Gray genes are candidates but never queries."""
    points = np.asarray(data["coordinates"], dtype=np.float32)
    groups = np.asarray(data["labels"], dtype=int)
    nearest = np.asarray(data["nearest"], dtype=int)
    n = len(data["genes"])
    if (n != 10659 or len(set(data["genes"])) != n or data["pathways"] != list(PATHWAYS)
            or data["tumors"] != 132 or data["best_step"] != 558000
            or points.shape != (2, n, 2) or not np.isfinite(points).all()
            or groups.shape != (n,) or np.bincount(groups).tolist() != [472, 387, 222, 157, 97, 9324]):
        raise ValueError("Incorrect gene coverage, coordinates or pathway assignments for Figure 1D")
    if (nearest.shape != (2, n, K) or nearest.min() < 0 or nearest.max() >= n
            or (nearest == np.arange(n)[None, :, None]).any()
            or (np.diff(np.sort(nearest, axis=2), axis=2) == 0).any()):
        raise ValueError("Expected five distinct non-self neighbors per gene")
    query = groups != BACKGROUND
    matches = groups[nearest[:, query]] == groups[None, query, None]
    return points, groups, matches.mean(axis=(1, 2))


def draw_gene_map(ax, points, groups, *, compact=False):
    radius = 1.025 * np.max(np.abs(points))
    # Keep the entire cloud in gray behind the highlighted, mutually exclusive sets.
    for i in reversed(range(BACKGROUND + 1)):
        background = i == BACKGROUND
        size = (0.65 if background else 2.0) if compact else (1.9 if background else 5.2)
        ax.scatter(*points[groups == i].T, s=size, color=COLORS[i], marker=MARKERS[i],
                   alpha=.48 if background else .90, linewidth=0)
    ax.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal", xticks=[], yticks=[])


def legend(fig, center, top, *, compact=False):
    names = (*PATHWAYS.values(), "Other genes")
    # Matplotlib fills a multi-column legend down columns.
    handles = [Line2D([], [], marker=MARKERS[i], color=COLORS[i], ls="none",
                      markersize=4 if compact else 5.5, label=names[i])
               for i in (0, 3, 1, 4, 2, 5)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(center, top),
               frameon=False, ncol=3, borderaxespad=0, borderpad=0, handlelength=.85,
               handletextpad=.42, columnspacing=1.5 if compact else 2.4, labelspacing=.45)


def draw_checkpoint_arrow(initial, trained):
    fig = initial.figure
    left, right = initial.get_position(), trained.get_position()
    # Reserve 4 mm for the second map's vertical axis label.
    end = right.x0 - 4 / (25.4 * fig.get_figwidth())
    center = (left.x1 + end) / 2
    half_length = min(.31 * (end - left.x1), 14 / (72 * fig.get_figwidth()))
    y = (left.y0 + left.y1) / 2
    fig.add_artist(FancyArrowPatch(
        (center - half_length, y), (center + half_length, y),
        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9,
        shrinkA=0, shrinkB=0, color=GRAY, linewidth=.85,
    ))


def draw_panel(data, epoch_label):
    points, groups, rates = map_values(data)
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 5.2))
    fig.subplots_adjust(left=.085, right=.97, top=.74, bottom=.19, wspace=.32)
    fig.text(.015, .93, "D", fontsize=16, weight="bold")
    fig.text(.055, .93, "Gene token geometry across pretraining", fontsize=16, weight="bold")
    legend(fig, .515, .885)
    for ax, coords, rate, title in zip(axes, points, rates, ("Epoch 0", epoch_label), strict=True):
        draw_gene_map(ax, coords, groups)
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=8)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.text(.5, -.16, f"{rate:.1%} same pathway among {K} nearest genes",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.8, weight="bold", color=BLUE)
    draw_checkpoint_arrow(*axes)
    return fig


if __name__ == "__main__":
    shared.run_geometry_panel("1d", draw_panel, __doc__, gene_map_values, table_id=TABLE_ID)
