#!/usr/bin/env python3
"""Reproduce Fig. S1 with two paired standardized energy gaps at every checkpoint."""

import argparse
from collections import Counter
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from plot_inputs import DATA, MODE, figure_path
import supp1


TABLE = "supp1_new_gaps.csv"
WIDE = "M1000_128d"
N, N_CANCERS = 1056, 33
ENERGIES = ("self_energy", "same_cancer_energy", "other_cancer_energy")
GAPS = ("patient_gap", "cancer_gap")
SIZE = (297 / 25.4, 210 / 25.4)


def expected_measurements(trajectory, plot, groups):
    """Reconcile the six overlapping 128D checkpoints with the long trajectory."""
    steps = trajectory["planned_steps"]
    if (len(steps) != 84 or steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != 576000
            or trajectory["training"]["best_step"] != 558000 or 558000 not in steps):
        raise ValueError("Incomplete 128D trajectory or unexpected selected checkpoint")
    expected = {}
    for r in trajectory["probes"]:
        point = expected.setdefault((WIDE, r["step"]), {})
        key = r["panel"], r["metric"]
        if key in point or not math.isfinite(r["value"]):
            raise ValueError(f"Invalid trajectory measurement for {key}")
        point[key] = r["value"]
    keys = {(p, k) for p, metrics in supp1.METRICS.items() for k in metrics}
    if set(expected) != {(WIDE, s) for s in steps} or any(set(row) != keys for row in expected.values()):
        raise ValueError("Incomplete 128D measurements")
    for (arm, panel, metric), rows in groups.items():
        for r in rows:
            point = expected.setdefault((arm, r["step"]), {})
            if arm == WIDE and point.get((panel, metric)) != r["value"]:
                raise ValueError("The 128D trajectory and width comparison disagree")
            point[panel, metric] = r["value"]
    if len(expected) != len(steps) + 14 * len(plot.POSITIONS):
        raise ValueError("Unexpected checkpoint coverage")
    return expected


def paired_gaps(energies):
    """Return mean, sample SD and paired standardized difference, one row per gap."""
    if energies.shape != (N, 3) or not np.isfinite(energies).all():
        raise ValueError("Expected three finite energies per patient")
    # Subtract within patient *after* averaging masks, before any cohort reduction.
    differences = np.diff(energies, axis=1)
    means = differences.mean(axis=0)
    sds = differences.std(axis=0, ddof=1)
    if not np.all(np.isfinite(sds) & (sds > 0)):
        raise ValueError("A gap with zero or undefined SD cannot be standardized")
    return np.column_stack((means, sds, means / sds))


def prepare_table(plot, models, expected):
    """Use only the original saved matching scores. Export aggregate statistics."""
    from replay import PaperSource, sha256  # imported by supp1.source_inputs()

    receipt = PaperSource()
    core = plot.EXT + "pan_cancer_probe4/"
    paths = {v["path"]: key for key, v in receipt.files.items() if v["path"].endswith("/p4/energies.npz")}

    def verified(source):
        path = receipt.resolve(source)
        if sha256(path) != receipt.files[source]["sha256"]:
            raise ValueError(f"Changed matching input: {source}")
        return path

    roster = json.loads(verified(core + "patients.json").read_bytes())
    counts = Counter(p["cancer"] for p in roster)
    if (len(roster) != N or len({p["patient"] for p in roster}) != N or len(counts) != N_CANCERS
            or set(counts.values()) != {32} or any(p["pan_index"] != i for i, p in enumerate(roster))):
        raise ValueError("Expected 32 patients in each of 33 cancers")

    # Each row in the 64D export already averages the same five masks.
    core_scores = {key: np.full((N, 3), np.nan) for key in expected if key[0] != WIDE}
    with gzip.open(verified(core + "patient_scores.csv.gz"), "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            arm, step, i = row["arm"], int(row["step"]), int(row["pan_index"])
            m = models[arm]
            scores = core_scores[arm, step]
            if (row["seed"] != "0" or not 0 <= i < N or not np.isnan(scores[i, 0])
                    or any(row[k] != roster[i][k] for k in ("patient", "cancer"))
                    or row["energy_family"] != f'{m["loss"]}_{m["alignment"]}'):
                raise ValueError(f"Unmatched or duplicate patient for {arm} at step {step}")
            scores[i] = [float(row[k]) for k in ("self_energy", "same_energy", "other_energy")]
            if not np.isfinite(scores[i]).all():
                raise ValueError("Nonfinite 64D matching energy")

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("arm", "step", "energy_family", "patients", "cancers", "gap", "mean", "sample_sd", "d_z"))
    for (arm, step), reference in sorted(expected.items()):
        if arm == WIDE:
            key = f"probes/m1000_trajectory/results/by_step/step_{step:06d}/p4/energies.npz"
            with np.load(verified(paths[key]), allow_pickle=False) as archive:
                draws = archive["per_draw"]
                if draws.shape != (5, N, 3):
                    raise ValueError(f"Unexpected draw count for {arm} at {step}")
                scores = draws.mean(axis=0, dtype=np.float64)
                np.testing.assert_allclose(scores, archive["mean_energies"], rtol=0, atol=1e-12)
        else:
            scores = core_scores[arm, step]
        np.testing.assert_allclose(scores.mean(axis=0), [reference["C", k] for k in ENERGIES],
                                   atol=1e-12, rtol=0, err_msg=f"Energy mismatch for {arm} at {step}")
        family = f'{models[arm]["loss"]}_{models[arm]["alignment"]}'
        for name, stats in zip(GAPS, paired_gaps(scores), strict=True):
            writer.writerow((arm, step, family, N, N_CANCERS, name, *stats))
    return output.getvalue()


def checked_gaps(table, models, expected):
    values = {}
    for r in csv.DictReader(io.StringIO(table)):
        arm, step, gap = r["arm"], int(r["step"]), r["gap"]
        key = arm, step, gap
        mean, sd, dz = (float(r[k]) for k in ("mean", "sample_sd", "d_z"))
        if ((arm, step) not in expected or key in values or gap not in GAPS
                or int(r["patients"]) != N or int(r["cancers"]) != N_CANCERS
                or r["energy_family"] != f'{models[arm]["loss"]}_{models[arm]["alignment"]}'
                or not all(map(math.isfinite, (mean, sd, dz))) or sd <= 0
                or not math.isclose(mean, expected[arm, step]["D", gap], abs_tol=1e-12, rel_tol=0)
                or not math.isclose(mean / sd, dz, abs_tol=1e-12, rel_tol=0)):
            raise ValueError(f"Invalid standardized measurement for {key}")
        values[key] = dz
    if set(values) != {(arm, step, gap) for arm, step in expected for gap in GAPS}:
        raise ValueError("Incomplete standardized gaps")
    return values


def inputs():
    """Both standardized figures use the same validated aggregate table."""
    plot = supp1.comparison_module()
    original = supp1.source_inputs(plot) if MODE == "prepare" else supp1.load_inputs(plot, DATA)
    trajectory, payload, layout = original
    axes, models, groups = plot.checked_inputs(payload, layout)
    expected = expected_measurements(trajectory, plot, groups)
    table = (prepare_table(plot, models, expected) if MODE == "prepare"
             else (DATA / TABLE).read_text(encoding="utf-8"))
    gaps = checked_gaps(table, models, expected)
    if MODE == "prepare":
        supp1.prepare_inputs(plot, DATA, *original)
        (DATA / TABLE).write_text(table, encoding="utf-8")
    return plot, trajectory, axes, models, groups, gaps


def page_arms(plot, spec):
    """Keep the color and marker assignments used by the original S1 legends."""
    if spec is None:
        return {WIDE: dict(color=plot.COLORS[0], marker="o", linestyle="-")}
    pairs = spec["pairs"]
    arms = (spec["arms"] if spec["axis"] == "view_geometry"
            else list(dict.fromkeys(arm for pair in pairs for arm in pair)))
    paired = len(pairs) > 1 and len(arms) == 2 * len(pairs)
    styles = {}
    for i, arm in enumerate(arms):
        j = i % 2 if paired else i
        styles[arm] = dict(color=plot.COLORS[i // 2 if paired else i], marker=("o", "^", "s")[j],
                           linestyle=("-", "--", "-.")[j])
    return styles


def draw_page(plt, data, spec):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plot, trajectory, _, models, groups, gaps = data
    long_run = spec is None
    steps = trajectory["planned_steps"] if long_run else plot.POSITIONS
    styles = page_arms(plot, spec)
    for style in styles.values():
        style.update(linewidth=1.5, markerfacecolor="white", markeredgewidth=1.05,
                     markersize=3.1 if long_run else 4.3)
    fig = plt.figure(figsize=SIZE)
    left, right = .084, .972
    title = "Pretraining the 128D FoundationDX encoder" if long_run else spec["title"]
    fig.text(left, .975, title, va="top", fontsize=19, color=plot.INK, weight="bold")
    if long_run:
        best = trajectory["training"]["best_step"]
        star = dict(marker="*", ms=12, mfc="#DAA132", mec=plot.INK, mew=.55, linestyle="none")
        fig.legend([Line2D([], [], **star)], [f"Selected checkpoint ({best // 1000}k)"],
                   loc="upper right", bbox_to_anchor=(right, .966), labelcolor=plot.INK, frameon=False,
                   borderaxespad=0, borderpad=0, fontsize=10)
    else:
        plot.draw_key(fig, spec, models, styles, left, right)

    titles = ("A · Probe 1 · Reactome neighbors", "B · Probe 1 · KEGG neighbors",
              "C · Probe 2 · Standardized patient gap", "D · Probe 2 · Standardized cancer gap")
    labels = ("Excess matches\n(out of 20)", "Excess matches\n(out of 20)",
              "Same cancer − self ($d_z$)", "Other cancer − same cancer ($d_z$)")
    top = .873 if long_run else plot.grid_top(spec["axis"])
    grid = fig.add_gridspec(2, 2, left=left, right=right, bottom=.105, top=top, wspace=.25, hspace=.43)
    axes = []
    for i, title in enumerate(titles):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        axes.append(ax)
        pathway = i < 2
        ax.set_title(title, fontsize=12, color=plot.INK, weight="bold", loc="left", pad=7)
        ax.set_ylabel(labels[i], fontsize=9, color=plot.INK)
        for arm, style in styles.items():
            if pathway:
                letter = "AB"[i]
                series = (sorted((r for r in trajectory["probes"] if r["panel"] == letter),
                                 key=lambda r: r["step"]) if long_run else groups[arm, letter, "excess_hits"])
                if [r["step"] for r in series] != list(steps):
                    raise ValueError(f"Unmatched pathway series for {arm}")
                values = [r["value"] for r in series]
                lower, upper = ([float(r[key]) for r in series] for key in ("lower", "upper"))
                ax.fill_between(steps, lower, upper, color=style["color"], alpha=.10, lw=0)
                ax.vlines(steps, lower, upper, color=style["color"], alpha=.4, lw=.7)
            else:
                values = [gaps[arm, step, GAPS[i - 2]] for step in steps]
            ax.plot(steps, values, **style, zorder=3)
            if long_run:
                ax.plot(best, values[steps.index(best)], zorder=5, **star)
        ticks = [0, 144000, 288000, 432000, 576000] if long_run else [0, 18000, 36000]
        ax.set_xticks(ticks, [f"{v // 1000}k" if v else "0" for v in ticks])
        margin = .022 * max(steps)
        ax.set_xlim(-margin, max(steps) + margin)
        ax.axhline(0, color="#9FB1C2", lw=.65, zorder=1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#DCE3EB", lw=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#A8B6C4")
        ax.tick_params(labelsize=8, colors=plot.MUTED)
    # Use a common scale for the two standardized gaps on each page.
    floor = min(ax.get_ylim()[0] for ax in axes[2:])
    ceil = max(ax.get_ylim()[1] for ax in axes[2:])
    for ax in axes[2:]:
        ax.set_ylim(floor, ceil)
    fig.text(.53, .035, "Pretraining optimizer updates", fontsize=10, color=plot.INK, ha="center")
    return fig


def render(output, data, draw, title, pages):
    """Write all pages as vector artwork and replace the destination only on success."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".s1-new-") as directory:
        work = Path(directory)
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"), XDG_CACHE_HOME=str(work / "cache"))
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        import pymupdf

        raw, staged = work / "pages.pdf", work / "output.pdf"
        with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}), PdfPages(
                raw, metadata={"CreationDate": None}) as pdf:
            for _, spec in pages:
                fig = draw(plt, data, spec)
                try:
                    pdf.savefig(fig)
                finally:
                    plt.close(fig)
        with pymupdf.open(raw) as doc:
            if len(doc) != len(pages):
                raise ValueError("Unexpected page count")
            for page in doc:
                if any(not page.rect.contains(pymupdf.Rect(w[:4])) for w in page.get_text("words")):
                    raise ValueError(f"Clipped labels on page {page.number + 1}")
            doc.set_metadata({"title": title})
            if len(pages) > 1:
                doc.set_toc([[1, heading, i] for i, (heading, _) in enumerate(pages, 1)])
            doc.save(staged, no_new_id=True, deflate=True)
        staged.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=figure_path("supp1_new"))
    output = parser.parse_args().output.resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF path")
    data = inputs()
    if MODE != "prepare":
        pages = [("Pretraining trajectory", None)] + [(spec["title"], spec) for spec in data[2]]
        render(output, data, draw_page, "Supplementary Figure 1. Standardized matching gaps", pages)


if __name__ == "__main__":
    main()
