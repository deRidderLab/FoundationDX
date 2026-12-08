"""Plot checkpoint pathway geometry, similarity matrices, and STAT1 neighbors."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.manifold import TSNE, smacof

from .pathway_geometry import ANCHOR, GENES_PER_GROUP, GROUP_LABELS, OUTPUT, SELECTED, SELECTED_WITH_WNT, WNT_OUTPUT
from .plot_learned_biology import (
    BLUE, GRAY, GRID, INK, ORANGE, PATHWAYS, TEAL, pathway_values, probe_inputs, save, style_axis,
)


GROUPS = (*GROUP_LABELS, "Background genes")
SHORT_GROUPS = ("Interferon", "DNA repair", "Extracellular matrix", "Background")
COLORS = (BLUE, ORANGE, TEAL, "#AEB9C4")
MARKERS = ("o", "s", "^", "o")
TSNE_PERPLEXITY = 15
PATHWAY_NEIGHBOR_COUNT = 5


def checkpoint_scatter(ax, folders, epoch_label, highlights):
    ids, initial = pathway_values(folders[0])
    trained_ids, trained = pathway_values(folders[1])
    if ids != trained_ids:
        raise ValueError("Reactome pathways differ between checkpoints")
    initial, trained = initial.mean(axis=0), trained.mean(axis=0)
    limits = (-.20, max(initial.max(), trained.max()) * 1.18)
    ax.plot(limits, limits, ls="--", lw=.9, color=GRAY)
    ax.scatter(initial, trained, s=10, c="#95ACC3", alpha=.54, linewidths=0)
    for accession, color, marker in highlights:
        index = ids.index(accession)
        ax.scatter(initial[index], trained[index], s=52, c=color, marker=marker,
                   edgecolors="white", lw=.7, zorder=3)
    ax.set_xscale("symlog", linthresh=.1)
    ax.set_yscale("symlog", linthresh=.1)
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ticks = [-.1, 0, .1, 1, 10]
    ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    ax.set_xlabel("Epoch 0 excess neighbors")
    ax.set_ylabel(f"{epoch_label} excess neighbors")
    style_axis(ax, grid_axis="both")
    ax.text(0, 1.025, f"{np.count_nonzero(trained > initial)} of {len(ids)} increased",
            transform=ax.transAxes, va="bottom", fontsize=9, weight="bold", color=BLUE)


def similarity_distances(similarity):
    distance = np.sqrt(np.maximum(0, 2 * (1 - similarity)))
    np.fill_diagonal(distance, 0)
    return distance


def align_maps(coordinates):
    centered = coordinates - coordinates.mean(axis=1, keepdims=True)
    rotation, _ = orthogonal_procrustes(centered[1], centered[0])
    centered[1] = centered[1] @ rotation
    return centered


def project_tsne(values, *, metric="precomputed"):
    return TSNE(
        n_components=2, metric=metric, method="exact", perplexity=TSNE_PERPLEXITY,
        init="random", learning_rate="auto", max_iter=1500, random_state=0,
    ).fit_transform(values.copy())


def embed(similarities):
    coordinates, stress = [], []
    for similarity in similarities:
        points, residual = smacof(
            similarity_distances(similarity), metric=True, n_components=2, n_init=8, random_state=0,
            max_iter=450, normalized_stress=True,
        )
        coordinates.append(points)
        stress.append(residual)
    return align_maps(np.stack(coordinates)), stress


def same_pathway_neighbor_rate(similarity, pathway_count=len(SELECTED)):
    groups = np.repeat(np.arange(pathway_count + 1), GENES_PER_GROUP)
    pathway_genes = groups < pathway_count
    neighbor_scores = similarity.copy()
    np.fill_diagonal(neighbor_scores, -np.inf)
    order = np.argsort(-neighbor_scores[pathway_genes], axis=1, kind="stable")
    neighbors = order[:, :PATHWAY_NEIGHBOR_COUNT]
    return np.mean(groups[neighbors] == groups[pathway_genes, None])


def maps_and_scatter(data, folders, epoch_label, *, local):
    pathways = tuple(data["pathways"])
    with_wnt = pathways == SELECTED_WITH_WNT
    labels = (*[PATHWAYS[accession] for accession in pathways], GROUPS[-1])
    colors = (*COLORS[:-1], "#75509D", COLORS[-1]) if with_wnt else COLORS
    markers = (*MARKERS[:-1], "D", MARKERS[-1]) if with_wnt else MARKERS
    if local:
        coordinates, stress = embed(data["neighbor_overlap"])
    else:
        similarities = data["similarities"]
        coordinates = align_maps(np.stack([
            project_tsne(similarity_distances(similarity)) for similarity in similarities
        ]))
        rates = [same_pathway_neighbor_rate(similarity, len(pathways)) for similarity in similarities]
    fig, axes = plt.subplots(1, 3, figsize=(12.7 if with_wnt else 11.3, 4.55))
    fig.subplots_adjust(left=.055, right=.974, top=.75, bottom=.19, wspace=.30)
    title = "Shared gene neighborhoods across pretraining" if local else "Gene token geometry across pretraining"
    fig.text(.055, .93, title, fontsize=16, weight="bold")
    handles = [
        Line2D([], [], marker=marker, color=color, ls="none", markersize=6, label=label)
        for label, color, marker in zip(labels, colors, markers, strict=True)
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.045, .88), ncol=len(labels),
               frameon=False, columnspacing=1.35, handletextpad=.4)
    for index, (ax, points, title) in enumerate(zip(axes[:2], coordinates, ("Epoch 0", epoch_label))):
        radius = 1.07 * np.max(np.abs(coordinates if local else points))
        for group in reversed(range(len(labels))):
            block = points[group * GENES_PER_GROUP:(group + 1) * GENES_PER_GROUP]
            ax.scatter(*block.T, s=27, c=colors[group], marker=markers[group],
                       alpha=.87, edgecolors="white", linewidth=.4)
        ax.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal", xticks=[], yticks=[])
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=8)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        if local:
            ax.text(.98, .025, f"Stress {stress[index]:.2f}", transform=ax.transAxes,
                    va="bottom", ha="right", fontsize=8, color=GRAY)
        else:
            ax.text(.5, -.083, f"{rates[index]:.1%} same-pathway among top {PATHWAY_NEIGHBOR_COUNT}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.8, weight="bold", color=BLUE)
    axes[2].set_title("All Reactome pathways", loc="left", weight="bold", fontsize=11, pad=19)
    checkpoint_scatter(axes[2], folders, epoch_label, zip(pathways, colors[:-1], markers[:-1], strict=True))
    if local:
        n = len(data["patient_rows"])
        fig.text(.055, .047,
                 f"Maps use top-20 neighbor overlap averaged across {n} tumors. Both use metric MDS and the same display scale.\n"
                 "The right panel uses a symmetric log scale and the original 1,056-tumor pathway probe.",
                 fontsize=8.5, color=GRAY, linespacing=1.5)
    stem = "pathway_neighbor_maps" if local else "pathway_gene_maps"
    if with_wnt:
        stem += "_wnt"
    save(fig, stem)
    if local:
        print(stem, "normalized MDS stress:", np.round(stress, 3))


def plot_heatmaps(data, epoch_label):
    initial, trained = data["similarities"]
    change = trained - initial
    np.fill_diagonal(change, np.nan)
    size = len(initial)
    boundaries = np.arange(GENES_PER_GROUP, size, GENES_PER_GROUP) - .5
    centers = np.arange(len(GROUPS)) * GENES_PER_GROUP + (GENES_PER_GROUP - 1) / 2

    fig = plt.figure(figsize=(11.2, 4.2))
    grid = fig.add_gridspec(1, 3, left=.16, right=.973, top=.775, bottom=.185, wspace=.52)
    ax0, ax1, ax2 = [fig.add_subplot(grid[0, i]) for i in range(3)]
    fig.text(.055, .932, "Which gene pairs change similarity?", fontsize=16, weight="bold")
    tumors = len(data["patient_rows"])
    fig.text(.055, .875, f"The same genes appear in the same order at both checkpoints. Similarities are averaged across {tumors} tumors.",
             fontsize=9.5, color=GRAY)
    for ax, matrix, title in zip(
        (ax0, ax1, ax2), (initial, trained, change), ("Epoch 0", epoch_label, "Change in cosine similarity"),
    ):
        if ax == ax2:
            limit = np.ceil(np.nanmax(np.abs(change)) * 10) / 10
            image = ax.imshow(matrix, vmin=-limit, vmax=limit, cmap="RdBu_r", interpolation="nearest")
        else:
            image = ax.imshow(matrix, vmin=-.3, vmax=1, cmap="viridis", interpolation="nearest")
        for boundary in boundaries:
            ax.axvline(boundary, lw=.6, color="white", alpha=.7)
            ax.axhline(boundary, lw=.6, color="white", alpha=.7)
        ax.set_title(title, loc="left", weight="bold", fontsize=10, pad=7)
        ax.set_xticks([])
        ax.set_yticks(centers, SHORT_GROUPS if ax == ax0 else [""] * len(GROUPS))
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if ax != ax1:
            colorbar = fig.colorbar(image, ax=ax, cax=ax.inset_axes([0, -.105, 1, .042]),
                                    orientation="horizontal")
            colorbar.set_ticks([-.3, 0, .5, 1] if ax == ax0 else [-limit, 0, limit])
            colorbar.ax.tick_params(length=0, labelsize=8)
            colorbar.outline.set_visible(False)
            if ax == ax0:
                colorbar.set_label("Cosine similarity (both checkpoints)", fontsize=8.5)

    save(fig, "pathway_similarity_heatmaps")


def anchor_rank_plot(ax, ranks, genes, members, epoch_label):
    ax.scatter(*ranks[:, ~members], s=3, c="#AEB9C4", alpha=.15, linewidths=0, rasterized=True)
    ax.scatter(*ranks[:, members], s=12, c=BLUE, alpha=.56, linewidths=0)
    ax.axhspan(.8, 20.5, color="#EAF3FA", zorder=0)
    ax.axhline(20.5, color=BLUE, lw=.75, alpha=.55)
    ax.axvline(20.5, color=GRAY, lw=.75, ls=":")
    ax.plot([1, len(genes)], [1, len(genes)], ls="--", color=GRAY, lw=.75)
    for gene, location in (("IFNAR2", (.29, .78)), ("IRF9", (.54, .70)), ("JAK1", (.76, .65))):
        index = np.flatnonzero(genes == gene).item()
        ax.scatter(*ranks[:, index], color=BLUE, edgecolor="white", s=30, lw=.5, zorder=4)
        ax.annotate(
            gene, ranks[:, index], xytext=location, textcoords="axes fraction", color=BLUE,
            fontsize=8.5, weight="bold", arrowprops=dict(arrowstyle="-", color=BLUE, lw=.65),
        )
    ax.set(xscale="log", yscale="log", xlim=(.82, len(genes) * 1.1),
           ylim=(len(genes) * 1.1, .82), box_aspect=1)
    ticks = [1, 10, 100, 1000, 10000]
    tick_labels = ["1", "10", "100", "1k", "10k"]
    ax.set_xticks(ticks, tick_labels)
    ax.set_yticks(ticks, tick_labels)
    ax.minorticks_off()
    ax.set_xlabel("Epoch 0 neighbor rank")
    ax.set_ylabel(f"{epoch_label} neighbor rank")
    ax.set_title("Change in neighbor rank", loc="left", fontsize=10.5, weight="bold", pad=10)
    style_axis(ax, grid_axis="both")


def plot_anchor(data, epoch_label):
    fig = plt.figure(figsize=(5.4, 5.6))
    rank_ax = fig.add_axes([.138, .118, .818, .72])
    fig.text(.05, .943, f"The gene neighborhood of {ANCHOR}", fontsize=16, weight="bold")
    fig.text(.05, .908, "Reactome-annotated genes ranked by mean token cosine similarity",
             fontsize=9.5, color=GRAY)
    keep = data["anchor_genes"] != ANCHOR
    genes = data["anchor_genes"][keep]
    members = data["anchor_members"][keep]
    scores = data["anchor_similarity"][:, keep]
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.argsort(order, axis=1) + 1
    anchor_rank_plot(rank_ax, ranks, genes, members, epoch_label)
    save(fig, "pathway_stat1_neighbors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-wnt", action="store_true", help="Plot the four-pathway t-SNE panel with WNT signaling.")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK, "pdf.fonttype": 42,
    })
    folders, labels = probe_inputs()
    epoch_label = labels[1].removeprefix("Best checkpoint (").removesuffix(")").capitalize()
    source = WNT_OUTPUT if args.with_wnt else OUTPUT
    pathways = SELECTED_WITH_WNT if args.with_wnt else SELECTED
    with np.load(source) as data:
        if tuple(data["pathways"]) != pathways:
            raise ValueError("Geometry file was created with a different pathway set")
        maps_and_scatter(data, folders, epoch_label, local=False)
        if not args.with_wnt:
            maps_and_scatter(data, folders, epoch_label, local=True)
            plot_heatmaps(data, epoch_label)
            plot_anchor(data, epoch_label)


if __name__ == "__main__":
    main()
