#!/usr/bin/env python3
"""Overlay task-level mutation AUPRC differences on the published bin summaries."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from plot_inputs import figure_path, plot_input
import figure_type


FIGURE_ROOT = Path(__file__).resolve().parents[1]
SOURCE = FIGURE_ROOT.parent / "mutation_tasks" / "outputs"
CHECKPOINT = "m1000_128d_best_validation_step558000"
TITLE = "A   Mutation prediction with pooling"
CAPTION = "Small markers show individual cancer–mutation tasks. Lines show bin means ± 1 SD."
METHODS = {
    "max": ("Max pooling", "#128173", "o"),
    "mean": ("Mean pooling", "#CB5529", "s"),
    "pma_native": ("PMA", "#7452A3", "D"),
    "trainable_attention": ("Trainable attention", "#B27D10", "^"),
}


def load_plot_data(methods=METHODS):
    deltas = pd.read_csv(SOURCE / "results" / "delta_vs_raw.csv")
    bins = pd.read_csv(SOURCE / "plots" / f"{CHECKPOINT}_binned_delta_auprc.csv")
    points = deltas.loc[deltas["model"].eq(CHECKPOINT) & deltas["head"].isin(methods)].copy()
    bins = bins.loc[bins["model"].eq(CHECKPOINT) & bins["head"].isin(methods)].copy()

    if set(points["head"]) != set(methods) or set(bins["head"]) != set(methods):
        raise ValueError("Missing task points or bin summaries for a requested head")
    if points.duplicated(["head", "task_id"]).any() or bins.duplicated(["head", "raw_bin"]).any():
        raise ValueError("Task points and bin summaries must be unique within each head")
    if not np.isfinite(points[["raw_mean_auprc", "delta_auprc_vs_raw"]]).to_numpy().all():
        raise ValueError("Non-finite task AUPRC in the saved paired results")
    if not np.isfinite(bins[["x_mean", "delta_mean", "delta_std"]]).to_numpy().all():
        raise ValueError("Non-finite AUPRC or standard deviation in the saved bin summaries")

    raw_auprc = points.pivot(index="task_id", columns="head", values="raw_mean_auprc")
    if raw_auprc.isna().to_numpy().any() or raw_auprc.nunique(axis=1).ne(1).any():
        raise ValueError("Heads must share the same tasks and raw-expression baseline AUPRCs")
    if not points.groupby("head").size().equals(bins.groupby("head")["n"].sum()):
        raise ValueError("The saved bin counts differ from the number of saved task points")
    return points, bins


def draw_panel(points, bins, *, methods=METHODS, title=TITLE, y_tick=0.1, caption=CAPTION):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    ink = "#24323C"
    with plt.rc_context({"font.size": 10, "text.color": ink}):
        fig, ax = plt.subplots(figsize=(7.1, 5.05))
        fig.subplots_adjust(left=0.13, right=0.975, top=0.895, bottom=0.17)
        fig.text(0.025, 0.945, title, fontsize=14, fontweight="bold")
        for head, (_, color, marker) in methods.items():
            rows = points.loc[points["head"].eq(head)]
            ax.scatter(
                rows["raw_mean_auprc"], rows["delta_auprc_vs_raw"],
                s=13, color=color, marker=marker, alpha=0.38, linewidths=0, zorder=2,
            )

        ax.axhline(0, color="#4C5962", linestyle="--", linewidth=0.9, zorder=3)
        for head, (label, color, marker) in methods.items():
            rows = bins.loc[bins["head"].eq(head)].sort_values("x_mean")
            ax.errorbar(
                rows["x_mean"], rows["delta_mean"], yerr=rows["delta_std"],
                label=label, color=color, marker=marker, markersize=4.7, markeredgewidth=0.55,
                markeredgecolor="white", linewidth=1.55, elinewidth=0.9,
                capsize=2.6, capthick=0.9, zorder=4,
            )

        ax.set_xlabel("Raw-expression LR AUPRC", color=ink)
        name = "FoundationDX" if "bilinear" in methods else "pooling"
        ax.set_ylabel(f"AUPRC ({name}) − AUPRC (LR)", color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E5E8", linewidth=0.5)
        ax.tick_params(axis="both", colors=ink, width=0.6)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_locator(MultipleLocator(y_tick))
        ax.margins(x=0.035, y=0.07)
        for spine in ax.spines.values():
            spine.set_color("#B6C0C6")
            spine.set_linewidth(0.7)
        from matplotlib.lines import Line2D
        keys = [Line2D([], [], color=col, marker=m, ms=5.5, lw=1.2, label=label)
                for label, col, m in methods.values()]
        placement = (dict(loc="lower left", ncol=2) if len(keys) > 1 else
                     dict(loc="lower right", bbox_to_anchor=(1, 1.055), borderaxespad=0))
        ax.legend(handles=keys, **placement, frameon=False, fontsize=8.5,
                  handlelength=1.5, columnspacing=1.1)
        if caption:
            fig.text(0.025, 0.042, caption, fontsize=8)
    return fig


def run_panel(panel, *, table_id, methods, title, y_tick=0.1, caption=CAPTION):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the source tables and print their coverage.")
    args = parser.parse_args()
    def prepare():
        points, bins = load_plot_data(methods)
        return {
            "points": points[["head", "task_id", "raw_mean_auprc", "delta_auprc_vs_raw"]].to_dict("records"),
            "bins": bins[["head", "raw_bin", "x_mean", "delta_mean", "delta_std", "n"]].to_dict("records"),
        }
    data = plot_input(table_id, prepare)
    points, bins = pd.DataFrame(data["points"]), pd.DataFrame(data["bins"])
    print(f"{points['task_id'].nunique()} tasks, {len(points)} task points, {len(bins)} bin summaries")
    if args.check:
        return

    from matplotlib import rc_context

    pdf = figure_path(panel)
    fig = draw_panel(points, bins, methods=methods, title=title, y_tick=y_tick, caption=caption)
    with rc_context(figure_type.MPL), TemporaryDirectory(prefix=f".{panel}-", dir=pdf.parent) as temporary:
        staged = Path(temporary) / pdf.name
        figure_type.format_mpl(fig, standalone=True)
        fig.savefig(staged, metadata={"CreationDate": None, "ModDate": None})
        figure_type.finish_panel(staged, panel[-1].upper(), mpl=True)
        staged.replace(pdf)
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    run_panel("2a", table_id="1e", methods=METHODS, title=TITLE)
