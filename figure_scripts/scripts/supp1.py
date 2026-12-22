#!/usr/bin/env python3
"""Draw Supplementary Figure 1, the training trajectory and nine design comparisons."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import tempfile


FIGURE_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = FIGURE_ROOT.parent / "probes/m1000_trajectory"
TRAJECTORY_SOURCE = TRAJECTORY / "results/exports/576k/results.json"
TRAJECTORY_TABLE = "supp1.json"
COMPARISON_SOURCE = FIGURE_ROOT.parent / "probes/pretraining_comparisons/two_probe_comparisons/plot.py"

INK, GRAY = "#18324D", "#66788C"
BLUE, GREEN, ORANGE = "#276CB6", "#34866d", "#C67B21"
PANELS = (
    ("A", "A · Probe 1: Reactome neighbours", "Excess matches\n(out of 20)"),
    ("B", "B · Probe 1: KEGG neighbours", "Excess matches\n(out of 20)"),
    ("C", "C · Probe 2: Pan-cancer matching energy", "Native energy\n(weighted MSE)"),
    ("D", "D · Probe 2: Patient and cancer energy gaps", "Energy difference"),
)
SERIES = {
    "excess_hits": (BLUE, "-", "o", "Pathway-neighbour enrichment"),
    "self_energy": (BLUE, "-", "o", "Same patient"),
    "same_cancer_energy": (GREEN, "--", "^", "Other patient, same cancer"),
    "other_cancer_energy": (ORANGE, ":", "s", "Other cancer"),
    "patient_gap": (BLUE, "-", "o", "Patient gap (same cancer − self)"),
    "cancer_gap": (ORANGE, "--", "^", "Cancer gap (other − same cancer)"),
}
METRICS = {
    "A": ("excess_hits",), "B": ("excess_hits",),
    "C": ("self_energy", "same_cancer_energy", "other_cancer_energy"),
    "D": ("patient_gap", "cancer_gap"),
}


def draw(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    import numpy as np

    steps = np.asarray(data["planned_steps"])
    best = data["training"]["best_step"]
    limit = 576000
    if steps[0] != 0 or steps[-1] != limit or best not in steps or not np.all(np.diff(steps) > 0):
        raise ValueError("Incomplete 0–576k checkpoint trajectory")
    rows = data["probes"]
    if len(steps) != 84 or len(rows) != len(steps) * sum(map(len, METRICS.values())):
        raise ValueError("Expected seven retained series at 84 checkpoints")

    height = 8.6
    fig = plt.figure(figsize=(11.5, height))
    grid = fig.add_gridspec(3, 2, left=0.105, right=0.98, bottom=0.57 / height,
                            top=1 - 0.94 / height, height_ratios=(1, 1.15, 1.05),
                            hspace=0.66, wspace=0.33)
    positions = (grid[0, 0], grid[0, 1], grid[1, :], grid[2, :])
    fig.text(0.105, 1 - 0.42 / height, "Pretraining the 128D FoundationDX encoder",
             fontsize=17.5, color=INK, fontweight="bold")
    for (panel, title, ylabel), position in zip(PANELS, positions, strict=True):
        ax = fig.add_subplot(position)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=12)
        ax.set_ylabel(ylabel, fontsize=9, color=INK)
        for metric in METRICS[panel]:
            series = sorted((r for r in rows if r["panel"] == panel and r["metric"] == metric),
                            key=lambda r: r["step"])
            if not np.array_equal([r["step"] for r in series], steps):
                raise ValueError(f"Incomplete series for {panel} / {metric}")
            values = np.asarray([r["value"] for r in series], dtype=float)
            lo = np.asarray([r.get("lower") for r in series], dtype=float)
            hi = np.asarray([r.get("upper") for r in series], dtype=float)
            color, style, marker, label = SERIES[metric]
            ax.plot(steps, values, color=color, ls=style, marker=marker, mfc="white",
                    ms=3.3, lw=1.5, label=label)
            valid = np.isfinite(lo) & np.isfinite(hi)
            if valid.any():
                ax.fill_between(steps, lo, hi, color=color, alpha=0.13, lw=0)
                ax.vlines(steps[valid], lo[valid], hi[valid], color=color, alpha=0.45, lw=0.7, zorder=2)
            ax.scatter([best], values[steps == best], marker="*", s=85, color="#d49a28",
                       edgecolors=INK, linewidths=0.4, zorder=5)

        ax.set_xlim(-limit * 0.012, limit * 1.015)
        ax.set_xticks(np.linspace(0, limit, 5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
        ax.tick_params(colors=GRAY, labelsize=8)
        ax.grid(axis="y", color="#DCE3EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A8B6C4")
        ax.axhline(0, color=GRAY, lw=0.65, ls=":", zorder=0)
        if panel in ("C", "D"):
            ax.legend(frameon=False, fontsize=8, ncol=len(METRICS[panel]), loc="upper right",
                      bbox_to_anchor=(1, 1.16))
        if panel == "D":
            ax.set_xlabel("Pretraining optimizer updates", fontsize=9, color=INK)
    return fig


def trajectory_inputs():
    raw = json.loads(TRAJECTORY_SOURCE.read_text(encoding="utf-8"))
    selected = []
    for row in raw["probes"]:
        # Older trajectory exports put matching energy in F and energy gaps in G.
        panel = {"F": "C", "G": "D"}.get(row["panel"], row["panel"])
        if row["metric"] in METRICS.get(panel, ()):
            item = {field: row[field] for field in ("panel", "metric", "step", "value", "lower", "upper")
                    if field in row}
            item["panel"] = panel
            selected.append(item)
    return dict(probes=selected, planned_steps=raw["planned_steps"], time=raw["time"],
                training={"best_step": raw["training"]["best_step"]})


def save_trajectory(data, output, png_output=None):
    """Render the first page and an optional PNG from the same trajectory."""
    import matplotlib.pyplot as plt

    with plt.rc_context({"pdf.fonttype": 42}):
        fig = draw(data)
        try:
            date = datetime.fromtimestamp(int(data["time"]), tz=timezone.utc)
            fig.savefig(output, format="pdf", dpi=180, facecolor="white", metadata={"CreationDate": date})
            if png_output is not None:
                fig.savefig(png_output, format="png", dpi=180, facecolor="white")
        finally:
            plt.close(fig)


def comparison_module():
    spec = importlib.util.spec_from_file_location("pretraining_probe_overlay", COMPARISON_SOURCE)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    return plot


def load_inputs(plot, directory):
    return (json.loads((directory / TRAJECTORY_TABLE).read_bytes()),
            (directory / plot.TABLE).read_bytes(),
            json.loads((directory / plot.LAYOUT).read_bytes()))


def source_inputs(plot):
    return trajectory_inputs(), *plot.prepared_inputs()


def prepare_inputs(plot, directory, trajectory, payload, layout):
    (directory / TRAJECTORY_TABLE).write_text(
        json.dumps(trajectory, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    (directory / plot.TABLE).write_bytes(payload)
    (directory / plot.LAYOUT).write_text(json.dumps(layout, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def assemble(output, trajectory, comparisons, layout):
    """Keep both native page sizes and vector artwork, with one bookmark per page."""
    import pymupdf

    with pymupdf.open(trajectory) as first, pymupdf.open(comparisons) as rest, pymupdf.open() as pdf:
        if len(first) != 1 or len(rest) != len(layout["axes"]) or len(rest) != 9:
            raise ValueError("Expected one trajectory page and nine comparison pages")
        pdf.insert_pdf(first)
        pdf.insert_pdf(rest)
        pdf.set_metadata({"title": "Supplementary Figure 1. Pretraining trajectory and design comparisons"})
        headings = ["Pretraining trajectory"] + [spec["title"] for spec in layout["axes"]]
        pdf.set_toc([[1, title, page] for page, title in enumerate(headings, start=1)])
        pdf.save(output, no_new_id=True, deflate=True)


def save_supplement(output, plot, trajectory, payload, layout, png_output=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".supp1-") as directory:
        work = Path(directory)
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "matplotlib"), XDG_CACHE_HOME=str(work / "cache"))
        first, rest = work / "trajectory.pdf", work / "comparisons.pdf"
        save_trajectory(trajectory, first, png_output)
        plot.write_pdf(rest, payload, layout)
        staged = work / "supp1.pdf"
        assemble(staged, first, rest, layout)
        staged.replace(output)


def main():
    from plot_inputs import DATA, MODE, figure_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=figure_path("supp1"))
    output = parser.parse_args().output.resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF path")
    plot = comparison_module()
    inputs = load_inputs(plot, DATA) if MODE == "redraw" else source_inputs(plot)
    if MODE == "prepare":
        prepare_inputs(plot, DATA, *inputs)
        return
    save_supplement(output, plot, *inputs)


if __name__ == "__main__":
    main()
