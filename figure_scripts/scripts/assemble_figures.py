#!/usr/bin/env python3
"""Assemble the A4 paper figures from the released inputs."""

import argparse
from contextlib import contextmanager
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
import figure_type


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
# Figure 4B combines three standalone TCGA-to-external comparisons.
COMPARISONS = (("4b", "Coxnet", "coxnet"), ("4c", "BulkRNABERT", "bulkrnabert"),
               ("4d", "BulkFormer", "bulkformer"))


def label(fig, x, y, value, **style):
    """Place text by its top edge, in mm from the top left of the sheet."""
    fig.text(x / PAGE_W, 1 - y / PAGE_H, value, va="top", **style)


def panel_letter(fig, x, y, letter):
    """Set each panel letter at final print size, independent of source artwork."""
    fig.panel_tags.append((x * PT_PER_MM, y * PT_PER_MM + 8.1, letter.upper()))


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
        ax.scatter(tasks.raw_mean_auprc, tasks.delta_auprc_vs_raw, s=10, marker=marker,
                   color=color, alpha=0.46, linewidths=0, zorder=2)
        ax.errorbar(summary.x_mean, summary.delta_mean, yerr=summary.delta_std,
                    label=name.removesuffix(" pooling"),
                    color=color, marker=marker, markersize=3.4, markeredgecolor="white",
                    markeredgewidth=0.45, linewidth=1.15, elinewidth=0.7, capsize=2, zorder=4)
    ax.axhline(0, color="#58636A", linestyle=(0, (3, 2)), linewidth=0.75, zorder=3)
    ylabel = ("AUPRC (FoundationDX)\n− AUPRC (LR)" if "bilinear" in methods
              else "AUPRC (pooling) − AUPRC (LR)")
    ax.set(xlim=(0.13, 1.02), xticks=np.arange(0.2, 1.01, 0.2),
           xlabel="Raw-expression LR AUPRC", ylabel=ylabel)
    ax.margins(y=0.07)
    style_axis(ax)
    keys = [Line2D([], [], color=col, marker=m, ms=4, lw=1.1, label=label)
            for label, col, m in methods.values()]
    ax.legend(handles=keys, loc="lower left", bbox_to_anchor=(0, 1.035),
              ncol=min(2, len(keys)), fontsize=7.4, frameon=False, handlelength=1.3,
              columnspacing=1.35, handletextpad=.5, borderaxespad=0)


def mutation_boxes(ax, pooling):
    methods = (
        ("Raw-expression logistic regression", "LR", "#80B1C8"),
        ("Raw-expression random forest", "RF", "#B2CCDA"),
        ("ARCHS4 autoencoder", "Autoencoder", "#C9D6DC"),
        ("BulkRNABERT", "BulkRNABERT", "#C9D6DC"),
        ("BulkFormer", "BulkFormer", "#C9D6DC"),
        ("M1000 max pooling", "Max", pooling["max"][1]),
        ("M1000 mean pooling", "Mean", pooling["mean"][1]),
        ("M1000 PMA", "PMA", pooling["pma_native"][1]),
        ("M1000 trainable attention", "Attn.", pooling["trainable_attention"][1]),
    )
    scores = pd.read_csv(DATA / "1g_scores.csv").pivot(index="task_id", columns="method",
                                                      values="mean_auprc")
    if len(scores) != 100 or set(scores) != {m[0] for m in methods} or scores.isna().any().any():
        raise ValueError("Figure 2B requires all nine methods on the same 100 tasks")
    medians = scores.median()
    methods = sorted(methods, key=lambda method: medians[method[0]], reverse=True)
    samples = [scores[name].to_numpy() for name, _, _ in methods]
    lines = {"color": INK, "linewidth": 0.65}
    boxes = ax.boxplot(samples, widths=0.55, whis=1.5, patch_artist=True,
                       boxprops={"edgecolor": INK, "linewidth": 0.65},
                       capprops=lines, whiskerprops=lines, medianprops={**lines, "linewidth": 0.95},
                       flierprops={"marker": "o", "markersize": 2.8, "markerfacecolor": "white",
                                   "markeredgecolor": INK, "markeredgewidth": 0.6})
    for artist, (_, _, color) in zip(boxes["boxes"], methods, strict=True):
        artist.set_facecolor(mpl.colors.to_rgba(color, .66))
    lr_median = medians["Raw-expression logistic regression"]
    ax.axhline(lr_median, color=AUBERGINE, linestyle=(0, (4, 2.5)), lw=.95, zorder=3,
               label=f"LR median ({lr_median:.4f})")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.045), fontsize=7.6, frameon=False,
              handlelength=2.4, borderaxespad=0)
    ax.set(ylim=(-0.015, 1.015), yticks=np.arange(0, 1.01, 0.2), ylabel="5fold mean AUPRC")
    ax.set_xticks(range(1, len(methods) + 1), [m[1] for m in methods], linespacing=1, fontsize=7.1,
                  rotation=37, rotation_mode="anchor", ha="right")
    style_axis(ax)


TRANSFER_MODELS = ("Coxnet", "BulkRNABERT", "BulkFormer")
TRANSFER_MODEL_LABELS = ("Coxnet", "BulkRNA\nBERT", "BulkFormer")
TRANSFER_CANCERS = ("Colon", "Soft tissue\nsarcoma", "Melanoma")
TRANSFER_BACKGROUNDS = ("#EAE2F0", "#F5F3EF", "#F5F3EF")


def transfer_data():
    scores = pd.read_csv(DATA / "1b_audit.csv")
    if len(scores) != 147 or set(scores.model) != set(TRANSFER_MODELS) or set(scores.cancer) != set(TRANSFER_CANCERS):
        raise ValueError("Figure 1b requires three matched models on 49 evaluations")
    lower = max(0, min(.4, np.floor(100 * (scores.auc.min() - .015)) / 100))
    upper = min(1, max(.6, np.ceil(10 * (scores.auc.max() + .015)) / 10))
    return scores, lower, upper


def transfer_bar(ax, scores, cancer_index, model, arm, pos, floor, *, marker="o", marker_area=6):
    cancer = TRANSFER_CANCERS[cancer_index]
    selected = scores.loc[(scores.model == model) & (scores.cancer == cancer) & (scores.setting == arm)]
    if len(selected) != (5 if arm == 1 else (4, 6, 7)[cancer_index]) or not selected.test_set.is_unique:
        raise ValueError(f"Unexpected test set coverage for {cancer}, {model}, arm {arm}")
    mean_score = selected.auc.mean()
    ax.bar(pos, mean_score - floor, bottom=floor, width=.54, color=AUBERGINE, linewidth=0)
    ax.scatter(np.full(len(selected), pos), selected.auc, s=marker_area, marker=marker, facecolor="white",
               edgecolor="#333333", lw=.4, zorder=3)
    return mean_score


def transfer_grid(fig):
    scores, lower, upper = transfer_data()
    left, right, gap = 44, 196, 1.8
    first_row, row_spacing, plot_height = 92.8, 17.1, 11.6
    groups = ("TCGA 5-fold CV", "External without ComBat", "External (ComBat)")
    width = (right - left - 2 * gap) / 3
    label(fig, left - 1.8, 86.5, "TD-AUC", ha="right", fontsize=7, weight="bold")
    for row, cancer in enumerate(TRANSFER_CANCERS):
        y = first_row + row * row_spacing
        fig.text(14 / PAGE_W, 1 - (y + plot_height / 2) / PAGE_H, cancer, va="center",
                 fontsize=9.4, weight="bold", linespacing=1.16)
        mean_y = y + plot_height + 1
        label(fig, left - 1.8, mean_y, "Mean", ha="right", fontsize=7, weight="bold")
        for arm, (heading, bg) in enumerate(zip(groups, TRANSFER_BACKGROUNDS, strict=True), 1):
            x = left + (arm - 1) * (width + gap)
            if row == 0:
                header = axes(fig, x, 80.5, width, 11)
                header.set_facecolor(bg)
                header.set(xticks=[], yticks=[], xlim=(0, 3), ylim=(0, 1))
                header.spines[:].set_visible(False)
                header.text(1.5, .76, heading, ha="center", va="center", fontsize=7, weight="bold")
                for j, name in enumerate(TRANSFER_MODEL_LABELS):
                    header.text(j + .5, .30, name, ha="center", va="center",
                                fontsize=7, linespacing=.96)
            pane = axes(fig, x, y, width, plot_height)
            pane.set_facecolor(bg)
            pane.set(xlim=(0, 3), ylim=(lower, upper), xticks=[], yticks=(.3, .5, upper))
            pane.tick_params(length=0, pad=2, labelsize=7.1, labelleft=arm == 1)
            pane.spines[:].set_visible(False)
            for tick in pane.get_yticks():
                pane.axhline(tick, lw=.5, color="#88828B" if tick == .5 else "#D3D0D2",
                             ls=(0, (3, 2)) if tick == .5 else "-", zorder=0)
            for j, model in enumerate(TRANSFER_MODELS):
                pos = j + .5
                score = transfer_bar(pane, scores, row, model, arm, pos, lower, marker_area=8)
                label(fig, x + pos * width / 3, mean_y, f"{score:.4f}", ha="center", fontsize=7)


def transfer_row(fig):
    """Put the three cancers on one shared scale across the page."""
    scores, lower, upper = transfer_data()
    left, width, spacing = 22.0, 54.6, 5.1
    header_top, models_top, plot_top, plot_height = 94.2, 101.5, 112.2, 14.5
    means_top, means_height = 127.6, 9.6
    headings = ("5-fold CV", "No ComBat", "ComBat")
    markers = ("o", "s", "^")
    fig.text(14.5 / PAGE_W, 1 - (means_top + .5 * means_height) / PAGE_H, "Mean",
             ha="center", va="center", rotation=90, fontsize=7, weight="bold")
    for cancer_index, cancer in enumerate(TRANSFER_CANCERS):
        x = left + cancer_index * (width + spacing)
        label(fig, x + width / 2, 89.2, cancer.replace("\n", " "), ha="center",
              fontsize=7, weight="bold")
        header = axes(fig, x, header_top, width, models_top - header_top)
        model_header = axes(fig, x, models_top, width, plot_top - models_top)
        means = axes(fig, x, means_top, width, means_height)
        for ax in (header, model_header, means):
            ax.set(xlim=(0, 9), ylim=(0, 1))
            ax.set_axis_off()
        pane = axes(fig, x, plot_top, width, plot_height)
        pane.set(xlim=(0, 9), ylim=(lower, upper), xticks=[], yticks=(.3, .5, upper))
        pane.spines[:].set_visible(False)
        pane.tick_params(length=0, pad=2, labelsize=7, labelleft=cancer_index == 0)
        if cancer_index == 0:
            pane.set_ylabel("TD-AUC", fontsize=7.2, labelpad=1.2, weight="bold")
        for tick in pane.get_yticks():
            pane.axhline(tick, lw=.5, color="#88828B" if tick == .5 else "#D3D0D2",
                         ls=(0, (3, 2)) if tick == .5 else "-", zorder=1)
        for arm, (heading, background) in enumerate(zip(headings, TRANSFER_BACKGROUNDS, strict=True), 1):
            start = (arm - 1) * 3
            for ax in (header, model_header, pane, means):
                ax.axvspan(start, start + 3, color=background, lw=0, zorder=0)
            if arm > 1:
                for ax in (model_header, pane, means):
                    ax.axvline(start, color="white", lw=.8, zorder=2)
                header.axvline(start, ymax=1 if arm == 2 else .53, color="white", lw=.8, zorder=2)
            header.text(start + 1.5, .28, heading, ha="center", va="center", fontsize=6.6)
            for j, (model, name, marker) in enumerate(zip(TRANSFER_MODELS, TRANSFER_MODEL_LABELS, markers, strict=True)):
                position = start + j + .5
                score = transfer_bar(pane, scores, cancer_index, model, arm, position, lower,
                                     marker=marker, marker_area=9)
                model_header.text(position, .055, name, rotation=90, rotation_mode="anchor",
                                  ha="left", va="center", fontsize=6.6, linespacing=.88)
                means.text(position, .96, f"{score:.4f}", rotation=90, rotation_mode="anchor",
                           ha="right", va="center", fontsize=7)
        header.text(1.5, .75, "TCGA", ha="center", va="center", fontsize=7.2, weight="bold")
        header.text(6, .75, "External", ha="center", va="center", fontsize=7.2, weight="bold")


def pathway_maps(fig):
    module = import_module("1d")
    data = json.loads((DATA / f"{module.TABLE_ID}.json").read_text())
    coordinates, groups, rates = module.map_values(data)
    module.legend(fig, 141.5 / PAGE_W, 1 - 147.8 / PAGE_H, compact=True)
    map_positions, map_top, map_width = (95, 152), 160.7, 42
    map_axes = []
    for x, points, rate, epoch in zip(map_positions, coordinates, rates,
                                      ("Epoch 0", data["epoch_label"]), strict=True):
        ax = axes(fig, x, map_top, map_width, map_width)
        module.draw_gene_map(ax, points, groups, compact=True)
        for spine in ax.spines.values():
            spine.set(color=GRID, linewidth=.6)
        ax.set_title(epoch, fontsize=9.4, weight="bold", pad=3)
        ax.set_xlabel("t-SNE 1", fontsize=7.2, labelpad=2)
        ax.set_ylabel("t-SNE 2", fontsize=7.2, labelpad=2)
        center = x + map_width / 2
        label(fig, center, 208.1, f"{rate:.1%} same pathway", ha="center", fontsize=7,
              color=module.BLUE)
        label(fig, center, 211.5, f"among {module.K} nearest genes", ha="center", fontsize=7)
        map_axes.append(ax)
    module.draw_checkpoint_arrow(*map_axes)


def pathway_scatter(fig):
    module = import_module("1c")
    data = json.loads((DATA / "1c.json").read_text())
    ax = axes(fig, 25, 157, 49, 49)
    module.checkpoint_scatter(ax, data, data["epoch_label"], compact=True)
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set_size(7.5)
        axis.labelpad = 1.1
    ax.tick_params(labelsize=7.1, pad=1, length=1.6)


def stat1_neighborhood(fig):
    module = import_module("1e")
    data = json.loads((DATA / "1d.json").read_text())
    ax = axes(fig, 25, 225, 49, 49)
    module.draw_ranks(ax, data, data["epoch_label"], compact=True)
    ax.set_xlabel("Epoch 0 neighbor rank", fontsize=7, labelpad=1)
    ax.set_ylabel(f"{data['epoch_label']} neighbor rank", fontsize=7, labelpad=.6)
    ax.tick_params(labelsize=7, pad=1, length=2)


def paired_tumors(fig):
    lefts, top, axis_width, axis_height = (95, 152), 230, 42, 44
    from PIL import Image

    from matplotlib.gridspec import GridSpec

    module = import_module("1f")
    data = json.loads((DATA / "1f.json").read_text())
    # The public layer contains the original paired tumor marks. Crop the two axes
    # at their original data coordinates and draw the released means in vector form.
    source_grid = GridSpec(1, 2, **module.PAIRED_GRID)
    with Image.open(DATA / "1f_paired_marks.png") as original:
        width, height = original.size
        xmin, xmax = -.28, 1.28
        ymin, ymax = data["ylim"]
        for i, (x, group) in enumerate(zip(lefts, data["groups"], strict=True)):
            if group["cancer"] != ("KICH", "KIRC")[i]:
                raise ValueError("Unexpected renal cancer in the paired pathway scores")
            ax = axes(fig, x, top, axis_width, axis_height)
            box = source_grid[0, i].get_position(fig)
            left, right = box.x0 * width, box.x1 * width
            pixel_top, pixel_bottom = (1 - box.y1) * height, (1 - box.y0) * height
            x0, y0, x1, y1 = int(np.floor(left)), int(np.floor(pixel_top)), int(np.ceil(right)), int(np.ceil(pixel_bottom))
            dx, dy = (xmax - xmin) / (right - left), (ymax - ymin) / (pixel_bottom - pixel_top)
            extent = (xmin + (x0 - left) * dx, xmax + (x1 - right) * dx,
                      ymin - (y1 - pixel_bottom) * dy, ymax + (pixel_top - y0) * dy)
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
            ax.tick_params(labelsize=7, pad=1.3, length=0, labelleft=True)
            ax.spines["left"].set_visible(False)
            ax.axhline(0, color="#687D93", lw=.6, ls=":", zorder=2)
            ax.plot([0, 1], group["mean"], lw=1.25, ms=3.6, marker="o", color="#266CBD", zorder=4)
            for j, value in enumerate(group["mean"]):
                # Keep the first mean outside the fan of paired trajectories.
                if j == 0:
                    shift, align, vertical = ((0, -13), "center", "top") if i == 0 else ((0, 10), "center", "bottom")
                else:
                    shift, align, vertical = (10, 0), "left", "center"
                ax.annotate(f"{value:+.2f}".replace("-", "−"), (j, value), xytext=shift,
                            textcoords="offset points", ha=align, va=vertical,
                            fontsize=7, color="#205D9F")
            ax.set_title(("Chromophobe RCC (KICH)", "Clear cell RCC (KIRC)")[i],
                         fontsize=7, weight="bold", pad=3)
            if i == 0:
                ax.set_ylabel("Excess neighbors relative\nto other cancers", fontsize=7.2, labelpad=1)


def tumor_legend(fig, x, y):
    for offset, name, alpha, width in ((0, "One tumor", .43, .7), (23, "Cancer mean", 1, 1.3)):
        left = x + offset
        fig.add_artist(Line2D([left / PAGE_W, (left + 4) / PAGE_W], [1 - y / PAGE_H] * 2,
                              marker="o", markevery=[1], ms=2.3, color="#266CBD", alpha=alpha,
                              lw=width, transform=fig.transFigure))
        label(fig, left + 5.3, y - 1.35, name, fontsize=7)


def figure_one(fig, *, compact_survival=False):
    panel_letter(fig, 14, 14, "a")
    panel_letter(fig, 14, 80.5, "b")
    if compact_survival:
        transfer_row(fig)
    else:
        transfer_grid(fig)
    panel_letter(fig, 14, 148, "c")
    label(fig, 21, 148.4, "Same-pathway neighbors (top 20)", fontsize=9.4, weight="bold")
    pathway_scatter(fig)
    panel_letter(fig, 80, 148, "d")
    pathway_maps(fig)
    panel_letter(fig, 14, 217, "e")
    label(fig, 25, 217.4, "STAT1 neighborhood", weight="bold", fontsize=9.4)
    stat1_neighborhood(fig)
    panel_letter(fig, 80, 217, "f")
    label(fig, 87, 217.4, "Respiratory electron transport", weight="bold", fontsize=9.4)
    tumor_legend(fig, 146, 219)
    paired_tumors(fig)
    # Omit the standalone letter while preserving the original drawing aspect.
    return [("1a", (14, 14, 182, 182 * 190 / 548), (0, 15, 548, 205))]


def figure_one_alternative(fig):
    return figure_one(fig, compact_survival=True)


def figure_two(fig):
    pooling = import_module("2a").METHODS
    panel_letter(fig, 14, 14, "a")
    panel_letter(fig, 108, 14, "b")
    delta = axes(fig, 25.5, 25.2, 75.5, 46.5)
    mutation_delta(delta, "1e", pooling)
    delta.set_yticks(np.arange(-.5, .11, .1))
    boxes = axes(fig, 119, 25.2, 77, 46.5)
    mutation_boxes(boxes, pooling)

    panel_letter(fig, 14, 91, "c")
    panel_letter(fig, 118, 91, "d")
    bilinear = axes(fig, 136.5, 98.8, 59.5, 56)
    mutation_delta(bilinear, "2b", import_module("2d").METHODS)
    bilinear.set_yticks(np.arange(-0.075, 0.101, 0.025))

    panel_letter(fig, 14, 170, "e")
    return [
        # Drop only the standalone tag strip. Keep the 2C artwork at its native print size.
        ("2c", (14, 97, 101.5, 69), (0, 6 * PT_PER_MM, 101.5 * PT_PER_MM, 75 * PT_PER_MM)),
        ("2e", (14, 167, 182, 117), None),
    ]


def domain_strip(fig):
    bars = pd.read_csv(DATA / "4a_bars.csv")
    points = pd.read_csv(DATA / "4a_points.csv")
    floor = max(0, min(0.4, np.floor(100 * (points.auc.min() - 0.015)) / 100))
    for i, (cancer, summary) in enumerate(bars.groupby("cancer", sort=False)):
        left, width = 40.5 + 48 * i, 40.5
        center = left + width / 2
        label(fig, center, 21.3, cancer.replace("\n", " "), fontsize=9.4, weight="bold", ha="center")
        label(fig, left + width / 6, 26.8, "TCGA", fontsize=7, weight="bold", ha="center")
        label(fig, left + 2 * width / 3, 26.8, "External", fontsize=7, weight="bold", ha="center")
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
            name = ("5-fold CV", "No ComBat", "ComBat")[row.setting - 1]
            label(fig, column_x, 31.2, name, fontsize=6.3, ha="center")
            label(fig, column_x, 66, f"{row.auc:.4f}", fontsize=7, ha="center")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="y", labelleft=i == 0, length=0, pad=2)
        if i == 0:
            ax.set_ylabel("TD-AUC", labelpad=2)
            label(fig, left - 1.5, 66, "Mean", fontsize=7, ha="right")


def load_cohort_comparisons():
    tables, means, limits = {}, {}, {}
    cohort_fields = ["label", "n_patients", "n_events"]
    counts = {"Colon": 4, "Soft tissue sarcoma": 6, "Melanoma": 7}
    for panel, _, model in COMPARISONS:
        table = pd.read_csv(DATA / f"{panel}_cohorts.csv").set_index(["cancer", "cohort"],
                                                                    verify_integrity=True)
        table = table.loc[list(counts)]
        if table.groupby(level="cancer").size().to_dict() != counts:
            raise ValueError(f"Unexpected displayed cohort counts in the {panel} source table")
        rows = pd.read_csv(DATA / f"{panel}_rows.csv")
        columns = ["m1000", f"{model}_none", f"{model}_combat"]
        mean = rows.loc[rows.is_mean].set_index("cancer", verify_integrity=True).loc[list(counts), columns]
        np.testing.assert_allclose(mean, table[columns].groupby(level="cancer").mean().loc[mean.index],
                                   atol=1e-12, rtol=0)
        counts_valid = (table.n_patients > 0) & table.n_events.between(0, table.n_patients)
        if not counts_valid.all() or not all(pd.api.types.is_integer_dtype(table[k])
                                             for k in ("n_patients", "n_events")):
            raise ValueError(f"Invalid cohort sizes or event counts in {panel}")
        table = table[cohort_fields + columns].copy()
        mean.columns = ["reference", "none", "pooled"]
        table.columns = cohort_fields + list(mean.columns)
        tables[panel], means[panel] = table, mean
        scale = pd.read_csv(DATA / f"{panel}_axes.csv").iloc[0]
        limits[panel] = (scale.minimum, scale.maximum)
    fields = cohort_fields + ["reference"]
    for panel, _, _ in COMPARISONS[1:]:
        pd.testing.assert_frame_equal(tables["4b"][fields], tables[panel][fields], check_exact=True)

    return tables, means, limits


def cohort_legend(fig, x, y, names, fontsize, spacing):
    handles = [Line2D([], [], linestyle="none", marker=marker, markersize=4.8,
                      markeredgecolor=color, markerfacecolor=color if marker == "s" else "none",
                      markeredgewidth=0.9) for marker, color in zip(ARM_MARKERS, ARM_COLORS)]
    fig.legend(handles, names, ncol=3, loc="center", bbox_to_anchor=(x / PAGE_W, 1 - y / PAGE_H),
               frameon=False, fontsize=fontsize, handlelength=0.9, columnspacing=spacing, handletextpad=0.35)


def cohort_table(fig, panels, tables, means, limits, area, bounds, ticks, fontsize, count_x):
    left, top, width, height = area
    cohorts = tables[panels[0][0]]
    layout = []
    y = 0
    for cancer, group in cohorts.label.groupby(level="cancer", sort=False):
        layout.append((cancer, None, f"{cancer} TD-AUC mean", y))
        for (_, cohort), name in group.items():
            y += 1
            layout.append((cancer, cohort, name, y))
        y += 1.4

    ax = axes(fig, left, top, width, height)
    ax.set(xlim=(0, width), ylim=(layout[-1][3] + 0.5, -0.5))
    ax.set_axis_off()
    for cancer, cohort, name, row_y in layout:
        is_mean = cohort is None
        if is_mean:
            ax.add_patch(Rectangle((0, row_y - 0.49), width, 0.98, facecolor="#DFEBEF", edgecolor="none",
                                   zorder=0))
        else:
            row = cohorts.loc[(cancer, cohort)]
            ax.text(count_x, row_y, f"{row.n_patients:,}/{row.n_events:,}", va="center", ha="center",
                    fontsize=7, color="#415461")
        ax.text(0.8 if is_mean else 2.5, row_y, name, va="center", fontsize=fontsize,
                weight="bold" if is_mean else "normal")

    for (panel, _, _), (x0, x1) in zip(panels, bounds, strict=True):
        low, high = limits[panel]

        def score_x(value):
            return x0 + (value - low) * (x1 - x0) / (high - low)

        for tick in ticks:
            ax.axvline(score_x(tick), color=GRID, linewidth=0.45, zorder=1)
            label(fig, left + score_x(tick), top + height + 0.6, f"{tick:.1f}", fontsize=7, ha="center")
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
    label(fig, center, top + height + 4.1, "Time-dependent AUC", fontsize=8.5, ha="center")


def figure_four(fig):
    panel_letter(fig, 14, 14.3, "a")
    domain_strip(fig)
    tables, means, limits = load_cohort_comparisons()
    bounds = ((59.6, 95.6), (101.7, 137.7), (143.8, 179.8))
    panel_letter(fig, 14, 75.2, "b")
    cohort_legend(fig, 105, 77.5,
                  ("FoundationDX (no ComBat)", "Comparator (no ComBat)", "Comparator (ComBat)"),
                  7, 2.0)
    count_x = 49.8
    label(fig, 14.8, 83, "External cohort", fontsize=7, weight="bold")
    label(fig, 14 + count_x, 83, "N/events", fontsize=7, weight="bold", ha="center")
    for (_, name, _), (x0, x1) in zip(COMPARISONS, bounds, strict=True):
        label(fig, 14 + (x0 + x1) / 2, 83, name, fontsize=7, weight="bold", ha="center")
    cohort_table(fig, COMPARISONS, tables, means, limits, (14, 89, 182, 78), bounds,
                 (0.3, 0.5, 0.7, 0.9), 7, count_x)
    return []


def remove_pdf_text(page, regions):
    """Remove selected text from the in-memory artwork while preserving paths and images."""
    for region in regions:
        page.add_redact_annot(region, fill=False, cross_out=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)


@contextmanager
def assembly_page(number, draw):
    fig = Figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
    fig.panel_tags = []
    artwork = draw(fig)
    figure_type.format_mpl(fig)
    base = BytesIO()
    fig.savefig(base, format="pdf", dpi=300 if number == 1 else fig.dpi,
                metadata={"Title": f"Figure {number}", "CreationDate": None, "ModDate": None})
    with pymupdf.open(stream=base.getvalue(), filetype="pdf") as out:
        figure_type.fix_minus(out[0])
        for x, baseline, value in fig.panel_tags:
            figure_type.letter(out[0], x, baseline, value)
        for panel, (x, y, w, h), crop in artwork:
            target = pymupdf.Rect(x, y, x + w, y + h) * PT_PER_MM
            with pymupdf.open(ART / f"{panel}.pdf") as source:
                if len(source) != 1:
                    raise ValueError(f"Expected a single page for {panel}")
                clip = pymupdf.Rect(crop) if crop is not None else source[0].rect
                if panel in ("1a", "2c"):
                    # A crop alone would leave the standalone letter in the PDF text layer.
                    tag, = [w[:4] for w in source[0].get_text("words")
                            if w[4] == panel[-1].upper() and w[3] < clip.y0]
                    remove_pdf_text(source[0], [tag])
                elif panel == "2e":
                    # The assembly supplies the letter at final print size.
                    heading, = source[0].search_for("Progression-free survival across TCGA cancers")
                    tag, = [pymupdf.Rect(w[:4]) for w in source[0].get_text("words")
                            if w[4].upper() == "E" and w[2] < heading.x0 and w[1] < heading.y1]
                    remove_pdf_text(source[0], [tag, heading])
                    # Trim the full 7.5 mm title row, keeping the direction key below it.
                    title_height = 7.5 * PT_PER_MM
                    target.y0 += title_height * target.height / clip.height
                    clip.y0 += title_height
                out[0].show_pdf_page(target, source, 0, clip=clip, keep_proportion=True)
        yield out


def assemble(number, destination, *, compare_figure_one=False):
    draw = {1: figure_one, 2: figure_two, 4: figure_four}[number]
    with assembly_page(number, draw) as out:
        if number == 1 and compare_figure_one:
            with assembly_page(number, figure_one_alternative) as alternative:
                out.insert_pdf(alternative)
            out.set_toc([[1, "Current layout", 1], [1, "Alternative layout", 2]])
        out.save(destination, garbage=3, deflate=True, no_new_id=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=int, help="Figure numbers (default: 1 2 4)")
    parser.add_argument("--output", type=Path, default=ART, help="Directory for the assembled PDFs")
    parser.add_argument("--compare-figure1", action="store_true", help="Append an alternative layout to Figure 1")
    args = parser.parse_args()
    numbers = args.figures or [1, 2, 4]
    if len(set(numbers)) != len(numbers) or set(numbers) - {1, 2, 4}:
        parser.error("Choose distinct figure numbers from 1, 2 and 4")
    args.output.mkdir(parents=True, exist_ok=True)
    style = {**figure_type.MPL,
             "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
             "savefig.facecolor": "white"}
    with mpl.rc_context(style), TemporaryDirectory(dir=args.output, prefix=".assembly-") as staging:
        for number in numbers:
            assemble(number, Path(staging) / f"Figure{number}.pdf", compare_figure_one=args.compare_figure1)
        for number in numbers:
            name = f"Figure{number}.pdf"
            (Path(staging) / name).replace(args.output / name)
            print(args.output / name)


if __name__ == "__main__":
    main()
