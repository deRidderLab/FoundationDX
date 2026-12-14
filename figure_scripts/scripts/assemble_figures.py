#!/usr/bin/env python3
"""Assemble the single-page A4 paper figures from the released inputs."""

import argparse
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import pymupdf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "plot_data"
ART = ROOT / "figures"
PAGE_W, PAGE_H = 210, 297  # millimetres, portrait A4
PT_PER_MM = 72 / 25.4
INK = "#24323C"
GRID = "#DCE2E5"
AUBERGINE = "#593B5E"
ARM_COLORS = ("#216D80", "#62518B", "#AC501E")
ARM_MARKERS = ("o", "^", "s")
# Source IDs identify the standalone plotting tables. The A4 figure groups the first three in b.
COMPARISONS = (("4b", "Coxnet", "coxnet"), ("4c", "BulkRNABERT", "bulkrnabert"),
               ("4d", "BulkFormer", "bulkformer"), ("4e", "Coxnet", "coxnet"))


def label(fig, x, y, value, **style):
    """Place text by its top edge, in mm from the top left of the sheet."""
    fig.text(x / PAGE_W, 1 - y / PAGE_H, value, va="top", **style)


def panel_letter(fig, x, y, letter):
    label(fig, x, y, letter, fontsize=13, weight="bold")


def axes(fig, x, y, w, h):
    return fig.add_axes((x / PAGE_W, 1 - (y + h) / PAGE_H, w / PAGE_W, h / PAGE_H))


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.45)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#89959D")
        ax.spines[side].set_linewidth(0.55)
    ax.tick_params(length=2.4, width=0.55, pad=2)


def mutation_delta(ax, panel, methods):
    values = json.loads((DATA / f"{panel}.json").read_text())
    points, bins = (pd.DataFrame(values[name]) for name in ("points", "bins"))
    if set(points["head"]) != set(methods) or set(bins["head"]) != set(methods):
        raise ValueError(f"{panel} has an unexpected set of mutation heads")
    for head, (name, color, marker) in methods.items():
        tasks = points.loc[points["head"] == head]
        summary = bins.loc[bins["head"] == head].sort_values("x_mean")
        if len(tasks) != tasks.task_id.nunique() or len(tasks) != 100 or summary.n.sum() != len(tasks):
            raise ValueError(f"Incomplete or duplicated mutation tasks in {panel} {head}")
        ax.scatter(tasks.raw_mean_auprc, tasks.delta_auprc_vs_raw, s=8.5, marker=marker,
                   color=color, alpha=0.38, linewidths=0, zorder=2)
        ax.errorbar(summary.x_mean, summary.delta_mean, yerr=summary.delta_std,
                    label=name.removesuffix(" pooling"),
                    color=color, marker=marker, markersize=3.4, markeredgecolor="white",
                    markeredgewidth=0.45, linewidth=1.15, elinewidth=0.7, capsize=2, zorder=4)
    ax.axhline(0, color="#58636A", linestyle=(0, (3, 2)), linewidth=0.75, zorder=3)
    ax.set(xlim=(0.13, 1.02), xticks=np.arange(0.2, 1.01, 0.2),
           xlabel="Raw-expression LR AUPRC", ylabel="Δ AUPRC vs. raw LR")
    ax.margins(y=0.07)
    style_axis(ax)
    if len(methods) > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=2, fontsize=7, frameon=False,
                  handlelength=1.15, columnspacing=0.85, handletextpad=0.4, borderaxespad=0)


def mutation_boxes(ax):
    methods = (
        ("Raw-expression logistic regression", "LR", "#80B1C8"),
        ("Raw-expression random forest", "RF", "#B2CCDA"),
        ("ARCHS4 autoencoder", "AE", "#C9D6DC"),
        ("BulkRNABERT", "BulkRNABERT", "#C9D6DC"),
        ("BulkFormer", "BulkFormer", "#C9D6DC"),
        ("M1000 max pooling", "Max", "#B0D8AB"),
        ("M1000 mean pooling", "Mean", "#EEB8B6"),
        ("M1000 PMA", "PMA", "#CFBCE3"),
        ("M1000 trainable attention", "Attn.", "#CEBAB3"),
    )
    scores = pd.read_csv(DATA / "1d_scores.csv").pivot(index="task_id", columns="method",
                                                      values="mean_auprc")
    if len(scores) != 100 or set(scores) != {m[0] for m in methods} or scores.isna().any().any():
        raise ValueError("Figure 1d requires all nine methods on the same 100 tasks")
    samples = [scores[name].to_numpy() for name, _, _ in methods]
    lines = {"color": INK, "linewidth": 0.65}
    boxes = ax.boxplot(samples, widths=0.55, whis=1.5, patch_artist=True,
                       boxprops={"edgecolor": INK, "linewidth": 0.65},
                       capprops=lines, whiskerprops=lines, medianprops={**lines, "linewidth": 0.95},
                       flierprops={"marker": "o", "markersize": 2.8, "markerfacecolor": "white",
                                   "markeredgecolor": INK, "markeredgewidth": 0.6})
    for artist, (_, _, color) in zip(boxes["boxes"], methods, strict=True):
        artist.set_facecolor(color)
    ax.set(ylim=(-0.015, 1.015), yticks=np.arange(0, 1.01, 0.2), ylabel="Mean AUPRC")
    ax.set_xticks(range(1, len(methods) + 1), [m[1] for m in methods], linespacing=1, fontsize=7.1,
                  rotation=37, rotation_mode="anchor", ha="right")
    style_axis(ax)


def transfer_grid(fig):
    scores = pd.read_csv(DATA / "1b_audit.csv")
    models = ("Coxnet", "BulkRNABERT", "BulkFormer")
    cancers = ("Colon", "Soft tissue\nsarcoma", "Melanoma")
    if len(scores) != 147 or set(scores.model) != set(models) or set(scores.cancer) != set(cancers):
        raise ValueError("Figure 1b requires three matched models on 49 evaluations")
    lower = max(0, min(.4, np.floor(100 * (scores.auc.min() - .015)) / 100))
    upper = min(1, max(.6, np.ceil(10 * (scores.auc.max() + .015)) / 10))
    left, right = 24, 119.5
    header_height = 15
    first_row, row_spacing, plot_height = 117.2, 25.0, 15.3
    groups = ("TCGA\n5-fold CV", "External\nwithout ComBat", "External with\npooled ComBat")
    model_labels = ("Coxnet", "BulkRNA\nBERT", "Bulk\nFormer")
    group_width = (right - left - 3) / 3
    cells = []
    for arm, (heading, background) in enumerate(zip(groups, ("#EAE2F0", "#F5F3EF", "#F5F3EF")), 1):
        x = left + (arm - 1) * (group_width + 1.5)
        header = axes(fig, x, 94.4, group_width, header_height)
        header.set_facecolor(background)
        header.set(xticks=[], yticks=[], xlim=(0, 3), ylim=(0, 1))
        header.spines[:].set_visible(False)
        header.text(1.5, .76, heading, ha="center", va="center", fontsize=7.6, weight="bold")
        for j, name in enumerate(model_labels):
            header.text(j + .5, .30, name, ha="center", va="center",
                        fontsize=7, linespacing=.94)
        cells.append((arm, x, background))
    for row, cancer in enumerate(cancers):
        y = first_row + row * row_spacing
        label(fig, left, y - 4.7, cancer.replace("\n", " "), fontsize=8, weight="bold")
        mean_y = y + 16.15
        label(fig, left - 2, mean_y, "Mean", ha="right", fontsize=7, weight="bold")
        for arm, x, background in cells:
            pane = axes(fig, x, y, group_width, plot_height)
            pane.set_facecolor(background)
            pane.set(xlim=(0, 3), ylim=(lower, upper), xticks=[], yticks=(.3, .5, upper))
            pane.tick_params(length=0, pad=2, labelsize=7, labelleft=arm == 1)
            pane.spines[:].set_visible(False)
            if row == 1 and arm == 1:
                pane.set_ylabel("TD-AUC", fontsize=7.2, labelpad=1.2, weight="bold")
            for tick in pane.get_yticks():
                pane.axhline(tick, lw=.5, color="#88828B" if tick == .5 else "#D3D0D2",
                             ls=(0, (3, 2)) if tick == .5 else "-", zorder=0)
            for j, model in enumerate(models):
                selected = scores.loc[(scores.model == model) & (scores.cancer == cancer) & (scores.setting == arm)]
                if len(selected) != (5 if arm == 1 else (4, 6, 7)[row]) or not selected.test_set.is_unique:
                    raise ValueError(f"Unexpected test set coverage for {cancer}, {model}, arm {arm}")
                mean_score = selected.auc.mean()
                pos = j + .5
                pane.bar(pos, mean_score - lower, bottom=lower, width=.54, color=AUBERGINE, linewidth=0)
                pane.scatter(np.full(len(selected), pos), selected.auc, s=6, facecolor="white",
                             edgecolor="#333333", lw=.4, zorder=3)
                label(fig, x + pos * group_width / 3, mean_y, f"{mean_score:.4f}",
                      ha="center", fontsize=7.2, weight="normal")


def pathway_geometry(fig):
    module = import_module("1e")
    geometry = module.geometry
    data = json.loads((DATA / "1e.json").read_text())
    for x, name, color, marker in zip((15, 43, 69, 102), geometry.SHORT_GROUPS,
                                      geometry.COLORS, geometry.MARKERS, strict=True):
        fig.add_artist(Line2D([x / PAGE_W + .003], [1 - 200 / PAGE_H], marker=marker, markersize=4,
                              color=color, linestyle="none", transform=fig.transFigure))
        label(fig, x + 2.8, 198.65, name, fontsize=7)
    for x, points, rate, epoch in zip((15, 49), data["coordinates"], data["rates"],
                                      ("Epoch 0", data["epoch_label"]), strict=True):
        ax = axes(fig, x, 208.7, 27, 27)
        module.draw_gene_map(ax, np.asarray(points, dtype=np.float32), size=7, edge=.18)
        for spine in ax.spines.values():
            spine.set(color=GRID, linewidth=.6)
        ax.set_title(epoch, fontsize=7.4, weight="bold", pad=2)
        label(fig, x + 13.5, 236.5, f"{rate:.1%} in top 5", ha="center", fontsize=7.1,
              weight="bold", color=module.BLUE)
    ax = axes(fig, 93, 208.7, 27, 27)
    highlights = zip(geometry.SELECTED, geometry.COLORS[:-1], geometry.MARKERS[:-1], strict=True)
    module.checkpoint_scatter(ax, data, data["epoch_label"], highlights, compact=True)
    ax.set_xlabel("Epoch 0 excess neighbors")
    ax.set_ylabel(f"{data['epoch_label']} excess neighbors")
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set_size(7)
        axis.labelpad = .5
    ax.tick_params(labelsize=7, pad=.5, length=1.5)


def stat1_neighborhood(fig):
    module = import_module("1f")
    data = json.loads((DATA / "1f.json").read_text())
    ax = axes(fig, 150, 200.6, 35, 35)
    module.draw_ranks(ax, data, data["epoch_label"], compact=True)
    ax.set_xlabel("Epoch 0 neighbor rank", fontsize=7, labelpad=1)
    ax.set_ylabel(f"{data['epoch_label']} neighbor rank", fontsize=7, labelpad=.6)
    ax.tick_params(labelsize=7, pad=1, length=2)


def paired_tumors(fig):
    from PIL import Image

    from matplotlib.gridspec import GridSpec

    module = import_module("1g")
    data = json.loads((DATA / "1g.json").read_text())
    # The public layer contains the original paired tumor marks. Crop the two axes
    # at their original data coordinates and draw the released means in vector form.
    source_grid = GridSpec(1, 2, **module.PAIRED_GRID)
    with Image.open(DATA / "1g_paired_marks.png") as original:
        width, height = original.size
        xmin, xmax = -.28, 1.28
        ymin, ymax = data["ylim"]
        axis_width = 62
        for i, (x, group) in enumerate(zip((31, 123), data["groups"], strict=True)):
            if group["cancer"] != ("KICH", "KIRC")[i]:
                raise ValueError("Unexpected renal cancer in the paired pathway scores")
            ax = axes(fig, x, 254.8, axis_width, 20.2)
            box = source_grid[0, i].get_position(fig)
            left, right = box.x0 * width, box.x1 * width
            top, bottom = (1 - box.y1) * height, (1 - box.y0) * height
            x0, y0, x1, y1 = int(np.floor(left)), int(np.floor(top)), int(np.ceil(right)), int(np.ceil(bottom))
            dx, dy = (xmax - xmin) / (right - left), (ymax - ymin) / (bottom - top)
            extent = (xmin + (x0 - left) * dx, xmax + (x1 - right) * dx,
                      ymin - (y1 - bottom) * dy, ymax + (top - y0) * dy)
            marks = np.array(original.crop((x0, y0, x1, y1)))
            # The compact axes reduce line width at print size. Overprint the
            # same transparent ink to preserve each trajectory and its endpoints.
            alpha = marks[:, :, 3].astype(float) / 255
            marks[:, :, 3] = np.rint(255 * (1 - (1 - alpha) ** 2))
            ax.imshow(marks, extent=extent, origin="upper", aspect="auto",
                      interpolation="none", zorder=1)
            ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), yticks=[-.5, 0, .5, 1, 1.5],
                   xticks=[0, 1], xticklabels=data["labels"])
            style_axis(ax)
            ax.tick_params(labelsize=7, pad=1.3, length=0, labelleft=i == 0)
            ax.spines["left"].set_visible(False)
            ax.axhline(0, color="#687D93", lw=.6, ls=":", zorder=2)
            ax.plot([0, 1], group["mean"], lw=1.25, ms=3.6, marker="o", color="#266CBD", zorder=4)
            for j, value in enumerate(group["mean"]):
                ax.annotate(f"{value:+.2f}", (j, value), xytext=((-4 if j == 0 else 4), 1.5),
                            textcoords="offset points", ha="right" if j == 0 else "left", va="bottom",
                            fontsize=7.2, weight="bold", color="#205D9F")
            ax.set_title(("Chromophobe RCC (KICH)", "Clear cell RCC (KIRC)")[i],
                         fontsize=8, weight="bold", pad=2)
            if i == 0:
                ax.set_ylabel("Relative excess\nneighbors", fontsize=7.2, labelpad=1)
            label(fig, x + axis_width / 2, 279.8, f"Change {group['change']:+.2f}  [{group['low']:+.2f}, {group['high']:+.2f}]",
                  ha="center", fontsize=7.3)


def figure_one(fig):
    panel_letter(fig, 14, 14, "a")
    panel_letter(fig, 14, 87.6, "b")
    transfer_grid(fig)

    panel_letter(fig, 125, 87.6, "c")
    panel_letter(fig, 125, 142.5, "d")
    delta = axes(fig, 133.5, 103.5, 62, 26.5)
    mutation_delta(delta, "1c", import_module("1c").METHODS)
    delta.set_yticks([-.4, -.2, 0])
    boxes = axes(fig, 133.5, 150.7, 62, 25.9)
    mutation_boxes(boxes)
    for ax in (delta, boxes):
        ax.tick_params(labelsize=7)
        ax.yaxis.label.set_size(7)
    delta.xaxis.label.set_size(7)

    panel_letter(fig, 14, 192, "e")
    panel_letter(fig, 134, 192, "f")
    pathway_geometry(fig)
    stat1_neighborhood(fig)
    panel_letter(fig, 14, 244.9, "g")
    for x, name, alpha, width in ((143, "One tumor", .43, .7), (169, "Cancer mean", 1, 1.3)):
        fig.add_artist(Line2D([x / PAGE_W, (x + 4) / PAGE_W], [1 - 247 / PAGE_H] * 2,
                              marker="o", markevery=[1], ms=2.3, color="#266CBD", alpha=alpha,
                              lw=width, transform=fig.transFigure))
        label(fig, x + 5.3, 245.6, name, fontsize=7)
    paired_tumors(fig)
    return [("1a", (18, 19.8, 174, 66.3), (29, 26, 573, 238))]


def figure_two(fig):
    top = 14  # millimetres from the top of the A4 page
    panel_letter(fig, 14, top, "a")
    panel_letter(fig, 120.5, top, "b")
    ax = axes(fig, 134.5, top + 7.8, 60.5, 39)
    mutation_delta(ax, "2b", import_module("2b").METHODS)
    ax.set_yticks(np.arange(-0.075, 0.101, 0.025))
    return [
        ("2a", (14, top + 7.3, 101.5, 41), (38, 55, 856, 382)),
        ("2c", (14, top + 64.7, 182, 112), None),
    ]


def domain_strip(fig):
    bars = pd.read_csv(DATA / "4a_bars.csv")
    points = pd.read_csv(DATA / "4a_points.csv")
    floor = max(0, min(0.4, np.floor(100 * (points.auc.min() - 0.015)) / 100))
    for i, (cancer, summary) in enumerate(bars.groupby("cancer", sort=False)):
        left, width = 40.5 + 48 * i, 40.5
        center = left + width / 2
        label(fig, center, 21.3, cancer.replace("\n", " "), fontsize=9, weight="bold", ha="center")
        label(fig, left + width / 6, 26.8, "TCGA", fontsize=7.6, weight="bold", ha="center")
        label(fig, left + 2 * width / 3, 26.8, "External ComBat", fontsize=7.6, weight="bold", ha="center")
        ax = axes(fig, left, 36.2, width, 28.5)
        ax.set(xlim=(0.5, 3.5), ylim=(floor, 1), xticks=[], yticks=[floor, 0.5, 0.6, 0.8, 1])
        ax.axvspan(0.5, 1.5, color="#EAE2F0", lw=0)
        ax.axvspan(1.5, 3.5, color="#F5F3EF", lw=0)
        for value in (0.6, 0.8, 1):
            ax.axhline(value, linewidth=0.45, color="#D7DDE1")
        ax.bar(summary.setting, summary.auc - floor, bottom=floor, width=0.51, color=AUBERGINE)
        ax.axhline(0.5, linestyle=(0, (3, 2)), linewidth=0.6, color="#566672")
        subset = points[points.cancer == cancer]
        ax.scatter(subset.setting, subset.auc, s=10, facecolor="white", edgecolor="#333333",
                   linewidth=0.5, zorder=4)
        for row in summary.itertuples():
            column_x = left + (row.setting - 0.5) * width / 3
            name = ("5-fold CV", "None", "Pooled")[row.setting - 1]
            label(fig, column_x, 31.2, name, fontsize=7.2, ha="center")
            label(fig, column_x, 66, f"{row.auc:.4f}", fontsize=7.7, weight="bold", ha="center")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="y", labelleft=i == 0, length=0, pad=2)
        if i == 0:
            ax.set_ylabel("TD-AUC", labelpad=2)
            label(fig, left - 1.5, 66, "Mean", fontsize=7.3, ha="right")


def load_cohort_comparisons():
    # Join by cancer and source cohort ID. The same study can enter two different training designs.
    tables, means, limits = {}, {}, {}
    for panel, _, model in COMPARISONS:
        table = pd.read_csv(DATA / f"{panel}_cohorts.csv").set_index(["cancer", "cohort"],
                                                                    verify_integrity=True)
        counts = ({"Soft tissue sarcoma": 7, "Melanoma": 8} if panel == "4e" else
                  {"Colon": 4, "Soft tissue sarcoma": 6, "Melanoma": 7})
        table = table.loc[list(counts)]
        if table.groupby(level="cancer").size().to_dict() != counts:
            raise ValueError(f"Unexpected displayed cohort counts in the {panel} source table")
        rows = pd.read_csv(DATA / f"{panel}_rows.csv")
        columns = ["m1000", f"{model}_none", f"{model}_combat"]
        mean = rows.loc[rows.is_mean].set_index("cancer", verify_integrity=True).loc[list(counts), columns]
        np.testing.assert_allclose(mean, table[columns].groupby(level="cancer").mean().loc[mean.index],
                                   atol=1e-12, rtol=0)
        table = table[["label", *columns]].copy()
        table.columns = ["label", "reference", "none", "pooled"]
        mean.columns = ["reference", "none", "pooled"]
        tables[panel], means[panel] = table, mean
        scale = pd.read_csv(DATA / f"{panel}_axes.csv").iloc[0]
        limits[panel] = (scale.minimum, scale.maximum)
    external, lodo = tables["4b"], tables["4e"]
    for panel in ("4c", "4d"):
        pd.testing.assert_frame_equal(external[["label", "reference"]],
                                      tables[panel][["label", "reference"]], check_exact=True)
    shared = external.index.intersection(lodo.index)
    if len(shared) != 13 or not external.loc[shared, "label"].equals(lodo.loc[shared, "label"]):
        raise ValueError("Figure 4 cohort roster or cross-design cohort labels differ")

    return tables, means, limits


def cohort_legend(fig, x, y, names, fontsize, spacing):
    handles = [Line2D([], [], linestyle="none", marker=marker, markersize=4.8,
                      markeredgecolor=color, markerfacecolor=color if marker == "s" else "none",
                      markeredgewidth=0.9) for marker, color in zip(ARM_MARKERS, ARM_COLORS)]
    fig.legend(handles, names, ncol=3, loc="center", bbox_to_anchor=(x / PAGE_W, 1 - y / PAGE_H),
               frameon=False, fontsize=fontsize, handlelength=0.9, columnspacing=spacing, handletextpad=0.35)


def cohort_table(fig, panels, tables, means, limits, area, bounds, ticks, fontsize):
    left, top, width, height = area
    labels = tables[panels[0][0]].label
    layout = []
    y = 0
    for cancer, group in labels.groupby(level="cancer", sort=False):
        layout.append((cancer, None, f"{cancer} mean", y))
        for (_, cohort), name in group.items():
            y += 1
            layout.append((cancer, cohort, name, y))
        y += 1.4

    ax = axes(fig, left, top, width, height)
    ax.set(xlim=(0, width), ylim=(layout[-1][3] + 0.5, -0.5))
    ax.set_axis_off()
    for _, cohort, name, row_y in layout:
        is_mean = cohort is None
        if is_mean:
            ax.add_patch(Rectangle((0, row_y - 0.49), width, 0.98, facecolor="#DFEBEF", edgecolor="none",
                                   zorder=0))
        ax.text(0.8 if is_mean else 2.5, row_y, name, va="center", fontsize=fontsize + (0.1 if is_mean else 0),
                weight="bold" if is_mean else "normal")

    for (panel, _, _), (x0, x1) in zip(panels, bounds, strict=True):
        low, high = limits[panel]

        def score_x(value):
            return x0 + (value - low) * (x1 - x0) / (high - low)

        for tick in ticks:
            ax.axvline(score_x(tick), color=GRID, linewidth=0.45, zorder=1)
            label(fig, left + score_x(tick), top + height + 0.6, f"{tick:.1f}", fontsize=7.4, ha="center")
        for cancer, cohort, _, row_y in layout:
            scores = means[panel].loc[cancer] if cohort is None else tables[panel].loc[(cancer, cohort)]
            values = np.asarray([scores.reference, scores.none, scores.pooled])
            if not np.all((low - 1e-12 <= values) & (values <= high + 1e-12)):
                raise ValueError(f"TD-AUC outside the published {panel} scale")
            xs = score_x(values)
            ax.plot([xs.min(), xs.max()], [row_y, row_y], color="#98A8B1", lw=0.7, zorder=2)
            for i, x in enumerate(xs):
                size = (4.25, 3.8, 2.7)[i] * (1.3 if cohort is None else 1)
                ax.plot(x, row_y, marker=ARM_MARKERS[i], markersize=size, ls="none",
                        markeredgecolor=ARM_COLORS[i], markeredgewidth=0.8,
                        markerfacecolor=ARM_COLORS[i] if i == 2 else "none", zorder=3 + i)
    center = left + (bounds[0][0] + bounds[-1][1]) / 2
    label(fig, center, top + height + 4.1, "Time-dependent AUC", fontsize=8, ha="center")


def figure_four(fig):
    panel_letter(fig, 14, 14.3, "a")
    domain_strip(fig)
    tables, means, limits = load_cohort_comparisons()
    external = COMPARISONS[:3]
    bounds = ((45.3, 85.8), (92.3, 132.8), (139.3, 179.8))
    panel_letter(fig, 14, 75.2, "b")
    cohort_legend(fig, 105, 77.5,
                  ("FoundationDX (no ComBat)", "Comparator (no ComBat)", "Comparator (pooled ComBat)"),
                  7.8, 2.0)
    label(fig, 14.8, 83, "External cohort", fontsize=8.5, weight="bold")
    for (_, name, _), (x0, x1) in zip(external, bounds, strict=True):
        label(fig, 14 + (x0 + x1) / 2, 83, name, fontsize=8.5, weight="bold", ha="center")
    cohort_table(fig, external, tables, means, limits, (14, 89, 182, 82.5), bounds,
                 (0.3, 0.5, 0.7, 0.9), 8.1)

    panel_letter(fig, 14, 185, "c")
    cohort_legend(fig, 105, 187.4,
                  ("FoundationDX (no ComBat)", "Coxnet (no ComBat)", "Coxnet (pooled ComBat)"),
                  7.8, 2.0)
    cohort_table(fig, COMPARISONS[3:], tables, means, limits, (14, 199, 182, 67), ((45.3, 179.8),),
                 (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), 8.1)
    return []


def remove_pdf_text(page, regions):
    """Remove selected text from the in-memory artwork while preserving paths and images."""
    for region in regions:
        page.add_redact_annot(region, fill=False, cross_out=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)


def enlarge_workflow_labels(page):
    """Reletter the supplied workflow inside its existing boxes, on the in-memory copy only."""
    # Desired type size and usable width in original PDF points.
    sizes = {
        "Labeled patient cohort": (7.2, 86), "Pretraining": (7.1, 65),
        "Gene-token matrix": (7.1, 68), "Transfer learning": (7.1, 85),
        "Mean pooling": (7.2, 56), "Max pooling": (7.2, 56), "Attention pooling": (7.2, 56),
        "Prediction tasks": (7.4, 105), "Mutation / subtype": (6.6, 54),
        "Treatment response": (6.6, 54), "Direct expression models": (6.6, 72),
        "embedding dimensions": (6, 63), "outcomes train the task head": (6.2, 130),
        "low risk": (5.8, 28), "high risk": (5.8, 28),
        "Selected independent / held-out prognosis cohorts": (5.7, 116),
    }
    spans = [s for b in page.get_text("dict", flags=0)["blocks"] if b["type"] == 0
             for line in b["lines"] for s in line["spans"] if s["text"] in sizes]
    if len(spans) != len(sizes) or {s["text"] for s in spans} != sizes.keys():
        raise ValueError("The supplied workflow labels have changed; check the Figure 1a layout")
    # A narrow strip selects the original glyphs without selecting neighboring lines.
    strips = [(span["bbox"][0], span["origin"][1] - 0.3, span["bbox"][2], span["origin"][1])
              for span in spans]
    remove_pdf_text(page, strips)
    for span in spans:
        name = span["text"]
        size, width = sizes[name]
        font = "hebo" if span["flags"] & 16 else ("heit" if span["flags"] & 2 else "helv")
        unit_width = pymupdf.get_text_length(name, fontname=font, fontsize=1)
        size = min(size, width / unit_width)
        x0, _, x1, _ = span["bbox"]
        x = (x0 + x1 - size * unit_width) / 2
        page.insert_text((x, span["origin"][1] + 0.3), name, fontsize=size, fontname=font,
                         color=pymupdf.sRGB_to_pdf(span["color"]))


def enlarge_bilinear_annotations(page):
    """Keep the five small lines of diagram text legible in the half-page placement."""
    names = {"R answers", "per gene", "per-gene β", "one score", "per rank"}
    spans = [s for block in page.get_text("dict", flags=0)["blocks"] if block["type"] == 0
             for line in block["lines"] for s in line["spans"] if s["text"] in names]
    if len(spans) != len(names) or {s["text"] for s in spans} != names:
        raise ValueError("Check the annotation positions in the supplied Figure 2a diagram")
    remove_pdf_text(page, [s["bbox"] for s in spans])
    # Twenty source points print at seven points in the 101.5 mm diagram.
    size = 20
    font = pymupdf.Font("helv")
    text = pymupdf.TextWriter(page.rect)
    for span in spans:
        left, _, right, _ = span["bbox"]
        width = font.text_length(span["text"], fontsize=size)
        text.append(((left + right - width) / 2, span["origin"][1]), span["text"], font=font, fontsize=size)
    text.write_text(page, color=pymupdf.sRGB_to_pdf(spans[0]["color"]))


def assemble(number, destination):
    fig = Figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
    artwork = {1: figure_one, 2: figure_two, 4: figure_four}[number](fig)
    base = BytesIO()
    fig.savefig(base, format="pdf", dpi=300 if number == 1 else fig.dpi,
                metadata={"Title": f"Figure {number}", "CreationDate": None, "ModDate": None})
    with pymupdf.open(stream=base.getvalue(), filetype="pdf") as out:
        for panel, (x, y, w, h), crop in artwork:
            target = pymupdf.Rect(x, y, x + w, y + h) * PT_PER_MM
            with pymupdf.open(ART / f"{panel}.pdf") as source:
                if len(source) != 1:
                    raise ValueError(f"Expected a single page for {panel}")
                if panel == "1a":
                    enlarge_workflow_labels(source[0])
                elif panel == "2a":
                    enlarge_bilinear_annotations(source[0])
                elif panel == "2c":
                    # The letter and title are separate text in the standalone panel.
                    heading, = source[0].search_for("Progression-free survival across TCGA cancers")
                    remove_pdf_text(source[0], [heading])
                clip = pymupdf.Rect(crop) if crop is not None else source[0].rect
                out[0].show_pdf_page(target, source, 0, clip=clip, keep_proportion=True)
        out.save(destination, garbage=3, deflate=True, no_new_id=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=int, help="Figure numbers (default: 1 2 4)")
    parser.add_argument("--output", type=Path, default=ART, help="Directory for the assembled PDFs")
    args = parser.parse_args()
    numbers = args.figures or [1, 2, 4]
    if len(set(numbers)) != len(numbers) or set(numbers) - {1, 2, 4}:
        parser.error("Choose distinct figure numbers from 1, 2 and 4")
    args.output.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 8,
             "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
             "pdf.fonttype": 42, "savefig.facecolor": "white"}
    with mpl.rc_context(style), TemporaryDirectory(dir=args.output, prefix=".assembly-") as staging:
        for number in numbers:
            assemble(number, Path(staging) / f"Figure{number}.pdf")
        for number in numbers:
            name = f"Figure{number}.pdf"
            (Path(staging) / name).replace(args.output / name)
            print(args.output / name)


if __name__ == "__main__":
    main()
