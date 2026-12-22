"""Render pathway neighborhoods and matching gaps from the retained trajectory."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from trajectory_values import matching_line


def draw_gaps(source, output):
    data = json.loads(source.read_text())
    steps = np.asarray(data["planned_steps"])
    if len(steps) != 84 or steps[0] != 0 or steps[-1] != 576000 or np.any(np.diff(steps) <= 0):
        raise ValueError("Unexpected trajectory checkpoints")
    limit = steps[-1]
    ink, gray, blue, orange = "#18324D", "#66788C", "#276CB6", "#C67B21"
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(11.5, 6))
        grid = fig.add_gridspec(2, 2, left=.105, right=.98, bottom=.11, top=.91, hspace=.45, wspace=.33)
        definitions = (
            ("A", grid[0, 0], "Reactome neighbours", "Excess matches",
             [("excess_hits", blue, "-", "o", "")]),
            ("B", grid[0, 1], "KEGG neighbours", "Excess matches",
             [("excess_hits", blue, "-", "o", "")]),
            ("D", grid[1, :], "Patient and cancer energy gaps", "MSE difference",
             [("patient_gap", blue, "-", "o", "Same cancer − self"),
              ("cancer_gap", orange, "--", "^", "Other − same cancer")]),
        )
        for panel, position, title, ylabel, series in definitions:
            ax = fig.add_subplot(position)
            ax.set_title(title, loc="left", fontsize=11, weight="bold", color=ink, pad=10)
            ax.set_ylabel(ylabel, fontsize=9, color=ink)
            for metric, color, style, marker, label in series:
                rows = [r for r in data["probes"] if r["panel"] == panel and r["metric"] == metric]
                lookup = {r["step"]: r for r in rows}
                if len(rows) != len(steps) or lookup.keys() != set(steps):
                    raise ValueError(f"Incomplete trajectory for {panel} {metric}")
                values, lo, hi = np.array([[lookup[s].get(field) for s in steps]
                                           for field in ("value", "lower", "upper")], dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite trajectory for {panel} {metric}")
                ax.plot(steps, values, color=color, ls=style, marker=marker, mfc="white", ms=3.3, lw=1.5, label=label)
                matching_line(ax, steps, values)
                if np.isfinite(lo).any():
                    ax.fill_between(steps, lo, hi, color=color, alpha=.13, lw=0)
                    valid = np.isfinite(lo) & np.isfinite(hi)
                    ax.vlines(steps[valid], lo[valid], hi[valid], color=color, alpha=.45, lw=.7)
            ax.set_xlim(-limit * .012, limit * 1.015)
            ax.set_xticks(np.linspace(0, limit, 5))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
            ax.tick_params(colors=gray, labelsize=8)
            ax.grid(axis="y", color="#DCE3EB", linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#A8B6C4")
            ax.axhline(0, color=gray, lw=.65, ls=":", zorder=0)
            if panel == "D":
                ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.15))
                ax.set_xlabel("Pretraining optimizer updates", fontsize=9, color=ink)
        for suffix in ("pdf", "png"):
            path = output / f"pathway_and_matching_gaps_0_to_576000.{suffix}"
            fig.savefig(path, dpi=180, metadata={"CreationDate": None} if suffix == "pdf" else None)
        plt.close(fig)
    return {"checkpoint_positions": len(steps), "verified_measurements": 4 * len(steps)}
