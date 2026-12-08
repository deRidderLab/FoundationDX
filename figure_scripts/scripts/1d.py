#!/usr/bin/env python3
"""Overlay task-level mutation AUPRC differences on the published bin summaries."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from plot_inputs import figure_path, plot_input


FIGURE_ROOT = Path(__file__).resolve().parents[1]
SOURCE = FIGURE_ROOT.parent / "mutation_tasks" / "outputs"
CHECKPOINT = "m1000_128d_best_validation_step558000"
TITLE = "d   M1000 128D (epoch 775)"
CAPTION = "Small markers show individual cancer–mutation tasks. Lines show bin means ± 1 SD."
METHODS = {
    "max": ("Max pooling", "#2ca02c", "o"),
    "mean": ("Mean pooling", "#d62728", "s"),
    "pma_native": ("PMA", "#9467bd", "D"),
    "trainable_attention": ("Trainable attention", "#8c564b", "^"),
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

        ax.set_xlabel("Raw-expression LR mean AUPRC (trapezoidal)", color=ink)
        ax.set_ylabel("Mean AUPRC difference vs. raw-expression LR", color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E5E8", linewidth=0.5)
        ax.tick_params(axis="both", colors=ink, width=0.6)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_locator(MultipleLocator(y_tick))
        ax.margins(x=0.035, y=0.07)
        for spine in ax.spines.values():
            spine.set_color("#B6C0C6")
            spine.set_linewidth(0.7)
        ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=8, columnspacing=1.1)
        if caption:
            fig.text(0.025, 0.042, caption, fontsize=8)
    return fig


def run_panel(panel, *, methods, title, y_tick=0.1, caption=CAPTION):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the source tables and print their coverage.")
    args = parser.parse_args()
    def prepare():
        points, bins = load_plot_data(methods)
        return {
            "points": points[["head", "task_id", "raw_mean_auprc", "delta_auprc_vs_raw"]].to_dict("records"),
            "bins": bins[["head", "raw_bin", "x_mean", "delta_mean", "delta_std", "n"]].to_dict("records"),
        }
    data = plot_input(panel, prepare)
    points, bins = pd.DataFrame(data["points"]), pd.DataFrame(data["bins"])
    print(f"{points['task_id'].nunique()} tasks, {len(points)} task points, {len(bins)} bin summaries")
    if args.check:
        return

    from matplotlib import rc_context

    pdf = figure_path(panel)
    fig = draw_panel(points, bins, methods=methods, title=title, y_tick=y_tick, caption=caption)
    with rc_context({"pdf.fonttype": 42}), TemporaryDirectory(prefix=f".{panel}-", dir=pdf.parent) as temporary:
        staged = Path(temporary) / pdf.name
        fig.savefig(staged, metadata={"CreationDate": None, "ModDate": None})
        staged.replace(pdf)
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    run_panel("1d", methods=METHODS, title=TITLE)
