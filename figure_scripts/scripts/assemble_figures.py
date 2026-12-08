#!/usr/bin/env python3
"""Assemble the three single-page A4 figures from the released panels and plot tables."""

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
COMPARISONS = (("4b", "Coxnet", "coxnet"), ("4c", "BulkRNABERT", "bulkrnabert"),
               ("4d", "BulkFormer", "bulkformer"), ("4e", "Coxnet", "coxnet"))


def label(fig, x, y, value, **style):
    """Place text by its top edge, in mm from the top left of the sheet."""
    fig.text(x / PAGE_W, 1 - y / PAGE_H, value, va="top", **style)


def title(fig, x, y, letter, name):
    label(fig, x, y, letter, fontsize=13, weight="bold")
    label(fig, x + 5.8, y + 0.6, name, fontsize=10.4, weight="bold")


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
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=4, fontsize=7, frameon=False,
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
        ("M1000 trainable attention", "Attention", "#CEBAB3"),
    )
    scores = pd.read_csv(DATA / "1e_scores.csv").pivot(index="task_id", columns="method",
                                                      values="mean_auprc")
    if len(scores) != 100 or set(scores) != {m[0] for m in methods} or scores.isna().any().any():
        raise ValueError("Figure 1e requires all nine methods on the same 100 tasks")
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
    ax.set_xticks(range(1, len(methods) + 1), [m[1] for m in methods],
                  rotation=50, ha="right", rotation_mode="anchor", fontsize=7.1)
    style_axis(ax)


def figure_one(fig):
    title(fig, 14, 14.3, "a", "Raw-expression Coxnet")
    title(fig, 108, 14.3, "b", "BulkRNABERT")
    title(fig, 14, 127.5, "c", "Prediction from bulk gene expression")
    title(fig, 14, 207.5, "d", "M1000 pooling")
    title(fig, 108, 207.5, "e", "Mutation prediction")
    mutation_delta(axes(fig, 27, 219, 71, 48), "1d", import_module("1d").METHODS)
    mutation_boxes(axes(fig, 119, 219, 76, 48))
    # Crop the standalone titles. Their data, axes and four-decimal means fit beneath our headers.
    bar_crop = (4, 22, 276, 339)
    return [
        ("1a", (14, 21, 88, 102), bar_crop),
        ("1b", (108, 21, 88, 102), bar_crop),
        ("1c", (14, 134, 182, 69.5), (22, 24, 573, 239)),
    ]


def figure_two(fig):
    title(fig, 14, 14.3, "a", "Low-rank bilinear head")
    title(fig, 14, 91, "b", "Bilinear mutation prediction")
    ax = axes(fig, 41, 101, 135, 49)
    mutation_delta(ax, "2b", import_module("2b").METHODS)
    ax.set_yticks(np.arange(-0.075, 0.101, 0.025))
    return [
        ("2a", (14, 20.5, 182, 65.5), (38, 63, 856, 376)),
        ("2c-e", (14, 166.5, 182, 112), None),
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
        rows = pd.read_csv(DATA / f"{panel}_rows.csv")
        columns = ["m1000", f"{model}_none", f"{model}_combat"]
        mean = rows.loc[rows.is_mean].set_index("cancer")[columns]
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
    if ((len(external), len(lodo), len(shared)) != (19, 15, 13)
            or not external.loc[shared, "label"].equals(lodo.loc[shared, "label"])):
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
    title(fig, 14, 14.3, "a", "M1000 bilinear across domains")
    domain_strip(fig)
    tables, means, limits = load_cohort_comparisons()
    external = COMPARISONS[:3]
    bounds = ((45.3, 85.8), (92.3, 132.8), (139.3, 179.8))
    label(fig, 14, 73.4, "TCGA-trained external validation", fontsize=11, weight="bold")
    cohort_legend(fig, 105, 80.4,
                  ("M1000 bilinear (no ComBat)", "Comparator (no ComBat)", "Comparator (pooled ComBat)"),
                  7.8, 2.0)
    label(fig, 14.8, 86.1, "Validation cohort", fontsize=8.5, weight="bold")
    for (panel, name, _), (x0, x1) in zip(external, bounds, strict=True):
        label(fig, 14 + (x0 + x1) / 2, 85.4, f"{panel[-1]}   {name}", fontsize=9.8, weight="bold", ha="center")
    cohort_table(fig, external, tables, means, limits, (14, 92, 182, 92.5), bounds,
                 (0.3, 0.5, 0.7, 0.9), 8.1)

    title(fig, 14, 198, "e", "Leave-one-dataset-out validation")
    cohort_legend(fig, 62, 207.4, ("M1000 (no ComBat)", "Coxnet (no ComBat)", "Coxnet (pooled ComBat)"),
                  7.1, 0.95)
    cohort_table(fig, COMPARISONS[3:], tables, means, limits, (14, 213, 96, 60.5), ((42.7, 94.0),),
                 (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), 7.6)

    title(fig, 118, 198, "f", "Stage and MMR model comparison")
    # Include the entire supplied 432 × 364 pt page, using only uniform scaling and translation.
    return [("4f", (118, 210, 78, 78 * 364 / 432), None)]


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
        raise ValueError("The supplied workflow labels have changed; check the Figure 1c layout")
    for span in spans:
        x0, _, x1, _ = span["bbox"]
        baseline = span["origin"][1]
        # A narrow strip selects the original glyphs without selecting neighboring lines.
        page.add_redact_annot((x0, baseline - 0.3, x1, baseline), fill=False, cross_out=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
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


def assemble(number, destination):
    fig = Figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
    artwork = {1: figure_one, 2: figure_two, 4: figure_four}[number](fig)
    base = BytesIO()
    fig.savefig(base, format="pdf", metadata={"Title": f"Figure {number}", "CreationDate": None,
                                             "ModDate": None})
    with pymupdf.open(stream=base.getvalue(), filetype="pdf") as out:
        for panel, (x, y, w, h), crop in artwork:
            target = pymupdf.Rect(x, y, x + w, y + h) * PT_PER_MM
            with pymupdf.open(ART / f"{panel}.pdf") as source:
                if len(source) != 1:
                    raise ValueError(f"Expected a single page for {panel}")
                if panel == "1c":
                    enlarge_workflow_labels(source[0])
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
