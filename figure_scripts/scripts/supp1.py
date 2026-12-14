#!/usr/bin/env python3
"""Draw three probes of the FoundationDX encoder over its pretraining trajectory."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile


FIGURE_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = FIGURE_ROOT.parent / "probes/m1000_trajectory"
DATA = TRAJECTORY / "results/exports/576k/results.json"

INK, GRAY = "#18324D", "#66788C"
BLUE, GREEN, ORANGE = "#276CB6", "#34866d", "#C67B21"
PANELS = (
    ("A", "A · Probe 1: Reactome neighbours", "Excess matches\n(out of 20)"),
    ("B", "B · Probe 1: KEGG neighbours", "Excess matches\n(out of 20)"),
    ("C", "C · Probe 2: COAD full gene tokens", "Mean between-CMS\ncosine distance"),
    ("D", "D · Probe 2: COAD native 128D PMA", "Mean between-CMS\ncosine distance"),
    # F and G are the matching-energy panels in the original four-probe data.
    ("F", "E · Probe 3: Pan-cancer matching energy", "Native energy\n(weighted MSE)"),
    ("G", "F · Probe 3: Patient and cancer energy gaps", "Energy difference"),
)
SERIES = {
    "excess_hits": (BLUE, "-", "o", "Pathway-neighbour enrichment"),
    "between": (BLUE, "-", "o", "Between-CMS distance"),
    "self_energy": (BLUE, "-", "o", "Same patient"),
    "same_cancer_energy": (GREEN, "--", "^", "Other patient, same cancer"),
    "other_cancer_energy": (ORANGE, ":", "s", "Other cancer"),
    "patient_gap": (BLUE, "-", "o", "Patient gap: same cancer − self"),
    "cancer_gap": (ORANGE, "--", "^", "Cancer gap: other − same cancer"),
}
METRICS = {
    "A": ("excess_hits",), "B": ("excess_hits",), "C": ("between",), "D": ("between",),
    "F": ("self_energy", "same_cancer_energy", "other_cancer_energy"),
    "G": ("patient_gap", "cancer_gap"),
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
    rows = [r for r in data["probes"] if r["panel"] not in ("C", "D")] + data["probe2_between"]

    # Keep the original 15.5-inch figure's panel heights and gaps after removing the recovery row.
    original_rows = (1, 1, 1, 1.15, 1.05)
    original_hspace = 0.66
    mean_height = 15.5 * (0.865 - 0.085) / (len(original_rows) + (len(original_rows) - 1) * original_hspace)
    row_unit = mean_height * len(original_rows) / sum(original_rows)
    row_gap = original_hspace * mean_height
    row_weights = (1, 1, 1.15, 1.05)
    height = sum(row_weights) * row_unit + 3 * row_gap + 0.57 + 0.94
    fig = plt.figure(figsize=(11.5, height))
    grid = fig.add_gridspec(4, 2, left=0.105, right=0.98, bottom=0.57 / height,
                            top=1 - 0.94 / height, height_ratios=row_weights,
                            hspace=row_gap / (np.mean(row_weights) * row_unit), wspace=0.33)
    positions = (grid[0, 0], grid[0, 1], grid[1, 0], grid[1, 1], grid[2, :], grid[3, :])
    fig.text(0.105, 1 - 0.42 / height, f"Three probes of the 128D FoundationDX encoder over {limit:,} updates",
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
        if panel in ("F", "G"):
            ax.legend(frameon=False, fontsize=8, ncol=len(METRICS[panel]), loc="upper right",
                      bbox_to_anchor=(1, 1.16))
            ax.set_xlabel("Pretraining optimizer updates", fontsize=9, color=INK)
    return fig


def trajectory_inputs():
    raw = json.loads(DATA.read_text())
    selected = {}
    for key in ("probes", "probe2_between"):
        selected[key] = [
            {field: row[field] for field in ("panel", "metric", "step", "value", "lower", "upper") if field in row}
            for row in raw[key]
            if row["metric"] in METRICS.get(row["panel"], ())
            and ((row["panel"] in ("C", "D")) == (key == "probe2_between"))
        ]
    return dict(selected, planned_steps=raw["planned_steps"], time=raw["time"],
                training={"best_step": raw["training"]["best_step"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGURE_ROOT / "figures/supp1.pdf")
    output = parser.parse_args().output.resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF path")
    output.parent.mkdir(parents=True, exist_ok=True)
    from plot_inputs import plot_input
    data = plot_input("supp1", trajectory_inputs)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".supp1-") as work:
        os.environ["MPLCONFIGDIR"] = str(Path(work) / "matplotlib")
        os.environ["XDG_CACHE_HOME"] = str(Path(work) / "cache")
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib.pyplot as plt

        with plt.rc_context({"pdf.fonttype": 42}):
            fig = draw(data)
            try:
                date = datetime.fromtimestamp(int(data["time"]), tz=timezone.utc)
                staged = Path(work) / "supp1.pdf"
                fig.savefig(staged, format="pdf", dpi=180, facecolor="white", metadata={"CreationDate": date})
                staged.replace(output)
            finally:
                plt.close(fig)


if __name__ == "__main__":
    main()
