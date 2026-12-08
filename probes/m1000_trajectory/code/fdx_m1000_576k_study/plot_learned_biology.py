"""Compare pathway organization and tumor neighborhoods at two checkpoints."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np


STUDY = Path(__file__).resolve().parent
PREPARED = STUDY.parent / "fdx_axis_study" / "prepared"
MODEL = "M1000_128d"
PATHWAYS = {
    "R-HSA-913531": "Interferon signaling",
    "R-HSA-195721": "WNT signaling",
    "R-HSA-170834": "TGF-β receptor signaling",
    "R-HSA-73894": "DNA repair",
    "R-HSA-1474244": "Extracellular matrix organization",
    "R-HSA-611105": "Respiratory electron transport",
}
INK = "#18324D"
GRAY = "#61758A"
BLUE = "#276CB6"
ORANGE = "#B6571A"
TEAL = "#17796D"
GRID = "#DCE5ED"
CHECKPOINT_STYLES = [
    dict(marker="o", markerfacecolor="white", markeredgecolor=GRAY, color=GRAY),
    dict(marker="o", markerfacecolor=BLUE, markeredgecolor=BLUE, color=BLUE),
]


def probe_inputs():
    training = json.loads((STUDY / "exports/results.json").read_text())["training"]
    plan = json.loads((STUDY / "plan.json").read_text())
    best_step = training["best_step"]
    epoch = best_step / plan["settings"]["steps_per_epoch"]
    initial = STUDY.parent / "fdx_m1000_72k_study/probes" / MODEL / "step_000000/p12"
    best = STUDY / "probes" / MODEL / f"step_{best_step:06d}/p12"
    return (initial, best), ("Epoch 0", f"Best checkpoint (epoch {epoch:g})")


def pathway_values(folder):
    with np.load(folder / "pathway.npz") as data:
        reactome = data["collections"] == "Reactome"
        accessions = [name.rsplit(":", 1)[1] for name in data["pathway_names"][reactome]]
        counts = data["counts"][:, reactome]
        excess = (data["hits"][:, reactome] - data["chance"][:, reactome]) / counts
    return accessions, excess


def style_axis(ax, grid_axis="x"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.75)
    ax.tick_params(length=0, pad=6)


def legend(fig, labels, styles, *, left, columns):
    handles = [Line2D([], [], linestyle="none", markersize=6, **style) for style in styles]
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(left, .89),
        ncol=columns, frameon=False, borderaxespad=0, handletextpad=.4,
        columnspacing=1.2, labelcolor=INK,
    )


def save(fig, stem):
    for suffix in (".png", ".pdf"):
        path = STUDY / "figures" / (stem + suffix)
        fig.savefig(path, dpi=220)
        print(path)
    plt.close(fig)


def plot_pathways(folders, labels):
    ids, initial = pathway_values(folders[0])
    best_ids, best = pathway_values(folders[1])
    if ids != best_ids:
        raise ValueError("Reactome pathways differ between checkpoints")

    selected = [ids.index(accession) for accession in PATHWAYS]
    with np.load(PREPARED / "bootstrap.npz") as data:
        weights = data["pan"].astype(float)
    weights /= weights.sum(axis=1, keepdims=True)
    scores = np.stack([initial.mean(axis=0), best.mean(axis=0)])
    intervals = np.stack([
        np.percentile(weights @ values[:, selected], [2.5, 97.5], axis=0)
        for values in (initial, best)
    ])
    change = scores[1] - scores[0]

    fig = plt.figure(figsize=(9.4, 4.1))
    grid = fig.add_gridspec(
        1, 2, left=.285, right=.975, bottom=.20, top=.75,
        width_ratios=(2.0, 1), wspace=.40,
    )
    ax = fig.add_subplot(grid[0, 0])
    inset = fig.add_subplot(grid[0, 1])
    fig.text(.045, .94, "Gene tokens recover known pathways", fontsize=16, weight="bold")
    legend(fig, labels, CHECKPOINT_STYLES, left=.035, columns=2)
    y = np.arange(len(selected))[::-1]
    ax.hlines(y, scores[0, selected], scores[1, selected], color="#A8B9CA", lw=1.5)
    for means, (low, high), style in zip(scores[:, selected], intervals, CHECKPOINT_STYLES):
        ax.errorbar(means, y, xerr=[means - low, high - means], fmt="none",
                    color=style["color"], lw=1, capsize=2, zorder=3)
        ax.plot(means, y, linestyle="none", markersize=6, zorder=4, **style)
    ax.axvline(0, color=GRAY, lw=.9, zorder=1)
    ax.set_yticks(y, PATHWAYS.values())
    ax.set_ylim(-.55, len(selected) - .45)
    ax.set_xlim(min(-.3, intervals.min() - .08), max(3, intervals.max() + .08))
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.set_xlabel("Same-pathway neighbors above chance (top 20)", labelpad=9)
    style_axis(ax)

    bin_width = .5
    first_bin = min(-1, np.floor(change.min() / bin_width))
    last_bin = np.ceil(change.max() / bin_width)
    bins = np.arange(first_bin, last_bin + 1) * bin_width
    _, _, bars = inset.hist(change, bins=bins, color=BLUE, edgecolor="white", linewidth=.55)
    for left_edge, bar in zip(bins[:-1], bars):
        if left_edge < 0:
            bar.set_facecolor(GRAY)
    inset.axvline(0, color=GRAY, lw=.9)
    inset.set_title("All Reactome pathways", loc="left", fontsize=9.5, weight="bold", pad=19)
    inset.text(0, 1.025, f"{np.mean(change > 0):.1%} of {len(ids)} increased",
               transform=inset.transAxes, va="bottom", color=BLUE, weight="bold")
    inset.set_xlabel("Change in excess neighbors", labelpad=9)
    inset.set_ylabel("Pathways", labelpad=6)
    inset.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    inset.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    style_axis(inset, grid_axis="y")
    fig.text(.045, .045, f"{len(initial):,} patients across 33 cancers. Whiskers show pointwise 95% patient bootstrap intervals.",
             color=GRAY, fontsize=8.5)
    save(fig, "learned_biology_reactome")


def same_subtype_at_10(similarity, subtype):
    similarity = similarity.copy()
    np.fill_diagonal(similarity, -np.inf)
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :10]
    match_rate = (subtype[neighbors] == subtype[:, None]).mean(axis=1)
    by_subtype = np.array([match_rate[subtype == group].mean() for group in range(4)])
    return np.append(by_subtype, by_subtype.mean())


def cms_values(folders):
    with np.load(folders[0] / "coad.npz") as initial, np.load(folders[1] / "coad.npz") as best:
        subtype = initial["labels"].ravel()
        if not np.array_equal(subtype, best["labels"].ravel()):
            raise ValueError("CMS labels differ between checkpoints")
        scores = [same_subtype_at_10(1 - data["pooled_pma"], subtype) for data in (initial, best)]
    return np.stack(scores), len(subtype)


def plot_subtypes(folders, labels):
    scores, _ = cms_values(folders)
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
    save(fig, "learned_biology_cms")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    })
    inputs, checkpoint_labels = probe_inputs()
    plot_pathways(inputs, checkpoint_labels)
    plot_subtypes(inputs, checkpoint_labels)
