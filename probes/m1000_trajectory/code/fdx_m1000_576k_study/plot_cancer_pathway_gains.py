"""Plot cancer-associated gains in pathway gene neighborhoods from saved probes."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from .paper_biology import epoch
from .plot_learned_biology import BLUE, GRAY, INK, PREPARED, STUDY, probe_inputs, save, style_axis


CANCER_GROUPS = {
    "Digestive": ("ESCA", "STAD", "COAD", "READ", "PAAD", "LIHC", "CHOL"),
    "Head, neck & chest": ("HNSC", "LUAD", "LUSC", "MESO", "THYM"),
    "Genitourinary": ("KICH", "KIRC", "KIRP", "BLCA", "PRAD", "TGCT"),
    "Breast & gynecologic": ("BRCA", "CESC", "OV", "UCEC", "UCS"),
    "Endocrine": ("THCA", "ACC", "PCPG"),
    "CNS": ("GBM", "LGG"),
    "Melanoma": ("SKCM", "UVM"),
    "Blood": ("LAML", "DLBC"),
    "Sarcoma": ("SARC",),
}
CANCERS = tuple(cancer for group in CANCER_GROUPS.values() for cancer in group)
PATHWAYS = {
    "Reactome": {
        "R-HSA-192105": "Bile acid and bile salt synthesis",
        "R-HSA-6805567": "Keratinization",
        "R-HSA-112316": "Neuronal system",
        "R-HSA-913531": "Interferon signaling",
        "R-HSA-1474244": "Extracellular matrix organization",
        "R-HSA-73894": "DNA repair",
        "R-HSA-611105": "Respiratory electron transport",
    },
    "KEGG": {
        "Thyroid hormone synthesis": "Thyroid hormone synthesis",
        "Melanogenesis": "Melanogenesis",
        "Metabolism of xenobiotics by cytochrome P450": "Xenobiotic metabolism by CYP450",
        "Hematopoietic cell lineage": "Hematopoietic cell lineage",
    },
}
KEYS = tuple((library, accession) for library, pathways in PATHWAYS.items() for accession in pathways)
EXAMPLES = (
    ("CHOL", ("Reactome", "R-HSA-192105"), "Cholangiocarcinoma", "Bile acid synthesis"),
    ("THCA", ("KEGG", "Thyroid hormone synthesis"), "Thyroid carcinoma", "Thyroid hormone synthesis"),
)
KICH_EXAMPLE, KIRC_EXAMPLE = (
    (cancer, ("Reactome", "R-HSA-611105"), histology, "Respiratory electron transport")
    for cancer, histology in (
        ("KICH", "Chromophobe renal cell carcinoma"),
        ("KIRC", "Clear cell renal cell carcinoma"),
    )
)
EXAMPLE_CELLS = tuple((cancer, key) for cancer, key, *_ in EXAMPLES)


def saved_scores(folders, steps):
    cohort = json.loads((PREPARED / "patients.json").read_text())
    rows = np.load(PREPARED / "pan_cancer_indices.npy")
    patients = [cohort[i] for i in rows]
    labels = np.array([p["cancer"] for p in patients])
    if len(set(CANCERS)) != 33 or set(labels) != set(CANCERS) or len({p["patient"] for p in patients}) != len(rows):
        raise ValueError("Unexpected pan-cancer cohort")
    if not np.all(np.unique(labels, return_counts=True)[1] == 32):
        raise ValueError("The pathway comparison requires 32 patients per cancer")

    original = json.loads((STUDY / "exports/results.json").read_text())["probes"]
    reference = {
        (row["step"], row["panel"]): row["value"]
        for row in original if row["panel"] in ("A", "B") and row["metric"] == "excess_hits"
    }
    scores = []
    for folder, step in zip(folders, steps):
        with np.load(folder / "pathway.npz") as data:
            libraries = data["collections"]
            keys = [
                (library, name.rsplit(":", 1)[1] if library == "Reactome" else name)
                for library, name in zip(libraries, data["pathway_names"])
            ]
            counts = data["counts"]
            if counts.shape != (len(rows), len(keys)) or (counts <= 0).any():
                raise ValueError("Unexpected pathway probe shape or gene counts")
            values = (data["hits"] - data["chance"]) / counts
        for library, panel in (("Reactome", "A"), ("KEGG", "B")):
            np.testing.assert_allclose(values[:, libraries == library].mean(),
                                       reference[step, panel], atol=1e-10, rtol=1e-10)
        scores.append(values[:, [keys.index(key) for key in KEYS]])

    with np.load(PREPARED / "bootstrap.npz") as data:
        weights = data["pan"].astype(float)
    if weights.shape[1] != len(rows) or any(np.any(weights[:, labels == c].sum(axis=1) != 32) for c in CANCERS):
        raise ValueError("Patient bootstrap strata differ from the probe cohort")
    return np.stack(scores), labels, weights


def relative_scores(values, labels):
    means = np.stack([values[labels == cancer].mean(axis=0) for cancer in CANCERS])
    other = (means.sum(axis=0) - means) / (len(CANCERS) - 1)
    return means - other


def changes_by_cancer(scores, labels):
    return relative_scores(scores[1] - scores[0], labels)


def bootstrap_mean_gain(gains, focus, weights):
    return weights[:, focus] @ gains[focus] / focus.sum()


def gain_difference_interval(gains, focus, weights):
    featured = bootstrap_mean_gain(gains, focus, weights)
    other = bootstrap_mean_gain(gains, ~focus, weights)
    return np.percentile(featured - other, [2.5, 97.5])


def draw_heatmap_blocks(fig, grid, values, norm, highlights, *, show_cancers):
    axes = [fig.add_subplot(grid[i, 0]) for i in range(len(PATHWAYS))]
    start = 0
    for i, (ax, (library, pathways)) in enumerate(zip(axes, PATHWAYS.items())):
        stop = start + len(pathways)
        image = ax.imshow(values[:, start:stop].T, aspect="auto", interpolation="nearest",
                          cmap="RdBu_r", norm=norm)
        ax.set_yticks(np.arange(len(pathways)), pathways.values())
        show_labels = show_cancers and i == len(axes) - 1
        ax.set_xticks(np.arange(len(CANCERS)), CANCERS if show_labels else [])
        ax.tick_params(length=0, axis="both", pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if show_labels:
            plt.setp(ax.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor")
        fig.text(.047, ax.get_position().y1 + .02, library, fontsize=9.5, weight="bold", color=INK)

        col = 0
        for group, cancers in CANCER_GROUPS.items():
            if col > 0:
                ax.axvline(col - .5, lw=1.45, color="white")
            if i == 0:
                center = col + (len(cancers) - 1) / 2
                ax.text(center, 1.04, group, transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=7.5, color=GRAY)
            col += len(cancers)
        for cancer, (example_library, accession) in highlights:
            if library == example_library:
                x = CANCERS.index(cancer)
                y = list(pathways).index(accession)
                rect = Rectangle((x - .45, y - .44), .90, .88, fill=False, lw=1.35, edgecolor=INK)
                ax.add_patch(rect)
        start = stop
    return image


def draw_colorbar(fig, image, bounds, label):
    cax = fig.add_axes(bounds)
    colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    levels = np.array([.10, .25, .50, 1, 2])
    levels = levels[levels <= image.norm.vmax]
    ticks = np.r_[-levels[::-1], 0, levels]
    colorbar.set_ticks(ticks, labels=[f"{value:+g}" if value else "0" for value in ticks])
    colorbar.set_label(label, labelpad=3)
    colorbar.ax.tick_params(length=0, pad=4)
    colorbar.outline.set_visible(False)


def draw_heatmap(fig, contrast, epoch_labels, *, combined=False):
    grid = fig.add_gridspec(
        2, 1, left=.218, right=.979, bottom=.235, top=.775,
        hspace=.21, height_ratios=[len(group) for group in PATHWAYS.values()],
    )
    fig.text(.045, .937, "Pathway neighborhood gains across cancers", fontsize=17, weight="bold")
    if combined:
        fig.text(.045, .885, f"{epoch_labels[0]} to {epoch_labels[1].lower()}. Each tile compares one cancer’s gain "
                 "with the mean gain for the same pathway in the other cancers.", fontsize=9.5, color=GRAY)
        fig.text(.045, .028, "32 tumors per cancer. Outlined cells are shown below. The color scale expands values near zero.",
                 fontsize=8.5, color=GRAY)
    limit = np.ceil(np.abs(contrast).max() * 10) / 10
    norm = AsinhNorm(linear_width=.12, vmin=-limit, vmax=limit)
    highlights = EXAMPLE_CELLS if combined else (KICH_EXAMPLE[:2],)
    image = draw_heatmap_blocks(fig, grid, contrast, norm, highlights, show_cancers=True)
    draw_colorbar(fig, image, [.34, .112, .435, .026], "Difference in gain (excess same-pathway neighbors)")


def draw_checkpoint_pair(endpoint, gain, epoch_labels):
    fig = plt.figure(figsize=(13.7, 9.2))
    panels = fig.add_gridspec(2, 1, left=.218, right=.979, bottom=.146, top=.824, hspace=.36)
    fig.text(.045, .948, "Pathway neighborhoods across cancers", fontsize=17, weight="bold")

    limit = np.ceil(np.max(np.abs([endpoint, gain])) * 10) / 10
    norm = AsinhNorm(linear_width=.12, vmin=-limit, vmax=limit)
    titles = (
        f"Enrichment at {epoch_labels[1].lower()}",
        f"Change from {epoch_labels[0].lower()} to {epoch_labels[1].lower()}",
    )
    for i, (values, title) in enumerate(zip((endpoint, gain), titles)):
        panel = panels[i, 0]
        fig.text(.045, panel.get_position(fig).y1 + .052, title, fontsize=12, weight="bold")
        grid = panel.subgridspec(2, 1, hspace=.235, height_ratios=[len(group) for group in PATHWAYS.values()])
        image = draw_heatmap_blocks(fig, grid, values, norm, (KICH_EXAMPLE[:2],), show_cancers=i == 1)

    draw_colorbar(fig, image, [.34, .070, .435, .017], "Excess same-pathway neighbors relative to other cancers")
    save(fig, "cancer_pathway_checkpoint_and_gain")


def draw_paired_scores(ax, scores, epoch_labels, color=BLUE):
    x = np.arange(len(epoch_labels))
    offsets = np.random.default_rng(775).permutation(np.linspace(-.10, .10, scores.shape[1]))
    positions = x[:, None] + offsets
    mean = scores.mean(axis=1)
    ax.plot(positions, scores, color=color, lw=.65, alpha=.20)
    ax.scatter(positions.ravel(), scores.ravel(), s=10, color=color, alpha=.40, linewidths=0, zorder=2)
    ax.plot(x, mean, color=color, marker="o", ms=6, lw=1.75, zorder=4)
    ax.set_xticks(x, epoch_labels)
    ax.set_xlim(-.22, 1.22)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    style_axis(ax, grid_axis="y")
    return mean


def draw_patients(fig, scores, labels, weights, contrast, epoch_labels, *, examples=EXAMPLES, centered=False):
    single_panel = len(examples) == 1
    grid = fig.add_gridspec(1, len(examples), left=.14 if single_panel else .105,
                           right=.965, bottom=.218, top=.714, wspace=.17)
    axes = grid.subplots(sharey=True, squeeze=False)[0]
    fig.text(.048, .943, "Pathway neighborhoods in individual tumors", fontsize=16, weight="bold")
    legend = [
        Line2D([], [], lw=.9, marker="o", ms=3, color=BLUE, alpha=.42, label="One tumor, paired"),
        Line2D([], [], lw=1.7, marker="o", ms=5, color=BLUE, label="Mean of the featured cancer"),
    ]
    if not centered:
        legend.append(Line2D([], [], lw=1.55, ls="--", marker="s", ms=4.5, color=GRAY,
                             label="Mean of the other cancers"))
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.042, .893),
               ncol=len(legend), frameon=False, columnspacing=1.5, handletextpad=.5)

    x = np.arange(2)
    for ax, (cancer, key, tissue, pathway) in zip(axes, examples):
        p = KEYS.index(key)
        focus = labels == cancer
        featured = scores[:, focus, p]
        ref_mean = scores[:, ~focus, p].mean(axis=1)
        delta = scores[1, :, p] - scores[0, :, p]
        low, high = gain_difference_interval(delta, focus, weights)
        focus_gain = delta[focus].mean()
        reference_gain = ref_mean[1] - ref_mean[0]
        extra = focus_gain - reference_gain
        np.testing.assert_allclose(extra, contrast[CANCERS.index(cancer), p], atol=1e-10, rtol=1e-10)
        if centered:
            group_mean = draw_paired_scores(ax, featured - ref_mean[:, None], epoch_labels)
            np.testing.assert_allclose(group_mean[1] - group_mean[0], extra, atol=1e-10, rtol=1e-10)
            summary = f"Change {extra:+.2f}  [{low:+.2f}, {high:+.2f}]"
            ax.set_xlim(-.28, 1.28)
            for epoch_x, value, offset, alignment in zip(x, group_mean, (-26, 26), ("right", "left")):
                ax.annotate(f"{value:+.2f}", (epoch_x, value), xytext=(offset, 0), textcoords="offset points",
                            ha=alignment, va="center", color=BLUE, weight="bold", fontsize=9)
        else:
            draw_paired_scores(ax, featured, epoch_labels)
            ax.plot(x, ref_mean, color=GRAY, ls="--", marker="s", mfc="white", ms=5.5, lw=1.55, zorder=4)
            summary = (f"Gain {focus_gain:+.2f} in {cancer} and {reference_gain:+.2f} in the other cancers\n"
                       f"Difference {extra:+.2f}  [{low:+.2f}, {high:+.2f}]")
        ax.set_title(f"{pathway} in {cancer}", loc="left", fontsize=11.5, weight="bold", pad=20)
        ax.text(0, 1.022, f"{tissue} ({key[0]})", transform=ax.transAxes,
                va="bottom", fontsize=9, color=GRAY)
        ax.text(.5, -.175, summary,
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color=INK, linespacing=1.5)
        ax.axhline(0, color=GRAY, ls=":", lw=.75, alpha=.65)
        print(f"{cancer} {pathway}: gain {focus_gain:+.4f}, other {reference_gain:+.4f}, "
              f"difference {extra:+.4f}, interval [{low:+.4f}, {high:+.4f}]")

    if centered:
        ylabel = "Excess same-pathway neighbors\nrelative to other cancers"
    else:
        ylabel = "Same-pathway neighbors above chance"
        cohort_note = "32 paired tumors." if single_panel else "Each panel shows 32 paired tumors."
        note = f"{cohort_note} Brackets show a 95% stratified patient bootstrap interval for the difference in gain."
        fig.text(.048, .025, note, fontsize=8, color=GRAY, linespacing=1.4)
    axes[0].set_ylabel(ylabel, labelpad=7)


def annotate_kidney_gain_difference(fig, means, draws, y):
    difference = means[0] - means[1]
    low, high = np.percentile(draws[0] - draws[1], [2.5, 97.5])
    fig.text(.052, y, f"KICH − KIRC gain {difference:+.2f} neighbors per gene "
             f"(95% bootstrap interval {low:+.2f} to {high:+.2f})", fontsize=9, weight="bold")
    print(f"KICH − KIRC gain {difference:+.4f}, interval [{low:+.4f}, {high:+.4f}]")


def draw_kidney_checkpoints(scores, labels, weights, epoch_labels):
    _, key, _, pathway = KICH_EXAMPLE
    p = KEYS.index(key)
    gains = scores[1, :, p] - scores[0, :, p]
    fig = plt.figure(figsize=(9.45, 4.9))
    grid = fig.add_gridspec(1, 2, left=.111, right=.965, bottom=.167, top=.67, wspace=.17)
    axes = grid.subplots(sharey=True)
    fig.text(.052, .937, f"{pathway} in kidney tumors", fontsize=16, weight="bold")
    fig.text(.052, .882, f"{key[0]} · 32 paired tumors per cancer", fontsize=9, color=GRAY)

    colors = plt.get_cmap("RdBu_r")([.85, .15])
    means = []
    draws = []
    for ax, (cancer, _, histology, _), color in zip(axes, (KICH_EXAMPLE, KIRC_EXAMPLE), colors):
        focus = labels == cancer
        mean = draw_paired_scores(ax, scores[:, focus, p], epoch_labels, color=color)
        means.append(mean[1] - mean[0])
        draws.append(bootstrap_mean_gain(gains, focus, weights))
        ax.set_xlim(-.30, 1.30)
        ax.set_title(cancer, loc="left", fontsize=12, weight="bold", pad=20)
        ax.text(0, 1.022, histology, transform=ax.transAxes, va="bottom", fontsize=9, color=GRAY)
        for x, value, offset, alignment in zip(range(2), mean, (-23, 23), ("right", "left")):
            ax.annotate(f"{value:.2f}", (x, value), xytext=(offset, 0), textcoords="offset points",
                        ha=alignment, va="center", color=color, weight="bold", fontsize=9)

    annotate_kidney_gain_difference(fig, means, draws, .831)
    axes[0].set_ylabel("Same-pathway neighbors above chance", labelpad=7)
    fig.text(.052, .038, "Thin lines pair the two checkpoints for each tumor. Thick lines show cancer means.",
             fontsize=8.5, color=GRAY)
    save(fig, "cancer_pathway_patient_kich_kirc_epochs")


def draw_kidney_gains(scores, labels, weights, contrast, epoch_labels, *, relative):
    _, key, _, pathway = KICH_EXAMPLE
    p = KEYS.index(key)
    gains = scores[1, :, p] - scores[0, :, p]
    fig = plt.figure(figsize=(7.4, 4.75))
    ax = fig.add_axes([.175, .215, .785, .600 if relative else .555])
    fig.text(.052, .937, f"{pathway} in kidney tumors", fontsize=16, weight="bold")
    fig.text(.052, .882, f"{key[0]} · {epoch_labels[0]} to {epoch_labels[1].lower()}", fontsize=9, color=GRAY)

    tick_labels = []
    means = []
    draws = []
    rng = np.random.default_rng(775)
    colors = plt.get_cmap("RdBu_r")([.85, .15])
    for x, (cancer, _, histology, _) in enumerate((KICH_EXAMPLE, KIRC_EXAMPLE)):
        focus = labels == cancer
        values = gains[focus]
        sample_means = bootstrap_mean_gain(gains, focus, weights)
        if relative:
            values = values - gains[~focus].mean()
            sample_means -= bootstrap_mean_gain(gains, ~focus, weights)
            np.testing.assert_allclose(values.mean(), contrast[CANCERS.index(cancer), p], atol=1e-10, rtol=1e-10)
        mean = values.mean()
        low, high = np.percentile(sample_means, [2.5, 97.5])
        means.append(mean)
        draws.append(sample_means)
        color = colors[x]
        offsets = rng.permutation(np.linspace(-.135, .135, len(values)))
        ax.scatter(x - .105 + offsets, values, s=22, color=color, alpha=.50, linewidths=0, zorder=3)
        ax.errorbar(x + .15, mean, yerr=[[mean - low], [high - mean]], fmt="o", ms=6.5,
                    color=color, lw=1.55, capsize=3.2, zorder=4)
        ax.annotate(f"{mean:+.2f}", (x + .15, mean), xytext=(9, 0), textcoords="offset points",
                    va="center", color=color, weight="bold", fontsize=10)
        tick_labels.append(f"{cancer} · n = {len(values)}\n{histology}")
        print(f"{cancer} gain {mean:+.4f}, interval [{low:+.4f}, {high:+.4f}]")

    if relative:
        ax.axhline(0, color=GRAY, ls="--", lw=.85, zorder=2)
        ylabel = "Gain relative to other cancers\n(excess same-pathway neighbors)"
        caption = "Each dot is one tumor’s gain minus the mean gain of the other 32 cancers."
        suffix = "relative_gain"
    else:
        annotate_kidney_gain_difference(fig, means, draws, .831)
        ylabel = "Gain in same-pathway neighbors\nabove chance"
        caption = "Each dot shows one tumor’s gain between the two checkpoints."
        suffix = "gain"

    ax.set_xticks([0, 1], tick_labels)
    ax.set_xlim(-.49, 1.54)
    ax.margins(y=.10)
    ax.set_ylabel(ylabel, labelpad=9)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    style_axis(ax, grid_axis="y")
    ax.tick_params(axis="x", labelcolor=INK)
    fig.text(.052, .038, f"{caption}\n"
             "Large markers show cancer means with 95% stratified patient bootstrap intervals.",
             fontsize=8.5, color=GRAY, linespacing=1.45)
    save(fig, f"cancer_pathway_patient_kich_kirc_{suffix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--combined", action="store_true", help="Put the heatmap and patient panels in one figure.")
    mode.add_argument("--checkpoint-pair", action="store_true", help="Pair the trained checkpoint and gain heatmaps.")
    mode.add_argument("--kich-example", action="store_true", help="Plot paired respiratory electron transport scores in KICH.")
    mode.add_argument("--kidney-pair", action="store_true", help="Compare paired respiratory electron transport scores in KICH and KIRC.")
    mode.add_argument("--kidney-relative-checkpoints", action="store_true",
                      help="Center each kidney tumor score on the other cancers at the same checkpoint.")
    mode.add_argument("--kidney-checkpoints", action="store_true", help="Show paired scores at both checkpoints for KICH and KIRC.")
    mode.add_argument("--kidney-relative-gain", action="store_true", help="Plot kidney tumor gains relative to the other cancers.")
    mode.add_argument("--kidney-gain", action="store_true", help="Compare gains directly between KICH and KIRC.")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK, "pdf.fonttype": 42,
    })
    folders, _ = probe_inputs()
    steps = tuple(int(folder.parent.name.split("_")[-1]) for folder in folders)
    epoch_labels = [f"Epoch {epoch(step):g}" for step in steps]
    scores, labels, weights = saved_scores(folders, steps)
    contrast = changes_by_cancer(scores, labels)
    if args.checkpoint_pair:
        draw_checkpoint_pair(relative_scores(scores[1], labels), contrast, epoch_labels)
    elif args.kich_example:
        patients = plt.figure(figsize=(7.2, 5.05))
        draw_patients(patients, scores, labels, weights, contrast, epoch_labels, examples=(KICH_EXAMPLE,))
        save(patients, "cancer_pathway_patient_kich")
    elif args.kidney_pair:
        patients = plt.figure(figsize=(10.7, 5.05))
        draw_patients(patients, scores, labels, weights, contrast, epoch_labels, examples=(KICH_EXAMPLE, KIRC_EXAMPLE))
        save(patients, "cancer_pathway_patient_kich_kirc")
    elif args.kidney_relative_checkpoints:
        patients = plt.figure(figsize=(10.7, 5.05))
        draw_patients(patients, scores, labels, weights, contrast, epoch_labels,
                      examples=(KICH_EXAMPLE, KIRC_EXAMPLE), centered=True)
        save(patients, "cancer_pathway_patient_kich_kirc_relative_epochs")
    elif args.kidney_checkpoints:
        draw_kidney_checkpoints(scores, labels, weights, epoch_labels)
    elif args.kidney_relative_gain or args.kidney_gain:
        draw_kidney_gains(scores, labels, weights, contrast, epoch_labels, relative=args.kidney_relative_gain)
    elif args.combined:
        fig = plt.figure(figsize=(13.7, 10.1))
        heatmap, patients = fig.subfigures(2, 1, height_ratios=(5.25, 4.85), hspace=.02)
        draw_heatmap(heatmap, contrast, epoch_labels, combined=True)
        draw_patients(patients, scores, labels, weights, contrast, epoch_labels)
        save(fig, "cancer_pathway_heatmap_and_patients")
    else:
        heatmap = plt.figure(figsize=(13.7, 5.55))
        draw_heatmap(heatmap, contrast, epoch_labels)
        save(heatmap, "cancer_pathway_gain_heatmap")
        patients = plt.figure(figsize=(10.7, 5.05))
        draw_patients(patients, scores, labels, weights, contrast, epoch_labels)
        save(patients, "cancer_pathway_patient_examples")


if __name__ == "__main__":
    main()
