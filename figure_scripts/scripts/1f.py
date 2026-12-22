#!/usr/bin/env python3
"""Plot paired respiratory electron transport neighborhoods for KICH and KIRC."""

import argparse
import json
from importlib import import_module
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


FIGURE_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY_CODE = FIGURE_ROOT.parent / "probes" / "m1000_trajectory" / "code"
SOURCE = "cancer_pathway_patient_kich_kirc_relative_epochs"
PAIRED_GRID = dict(left=.105, right=.965, bottom=.218, top=.714, wspace=.17)


def example_values(probe, scores, labels, weights, contrast, epoch_labels):
    import numpy as np

    groups = []
    measurements = []
    for cancer, key, _, _ in (probe.KICH_EXAMPLE, probe.KIRC_EXAMPLE):
        column = probe.KEYS.index(key)
        focus = labels == cancer
        reference = scores[:, ~focus, column].mean(axis=1)
        centered = scores[:, focus, column] - reference[:, None]
        gain = scores[1, :, column] - scores[0, :, column]
        low, high = probe.gain_difference_interval(gain, focus, weights)
        change = contrast[probe.CANCERS.index(cancer), column]
        mean = centered.mean(axis=1)
        np.testing.assert_allclose(mean[1] - mean[0], change, rtol=1e-10, atol=1e-10)
        groups.append(dict(cancer=cancer, mean=mean.tolist(), low=low, high=high, change=change))
        measurements.append(centered)
    return dict(labels=epoch_labels, groups=groups), measurements


def draw_panel(probe, data, measurements=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from plot_inputs import DATA

    fig = plt.figure(figsize=(10.7, 5.05))
    grid = fig.add_gridspec(1, 2, **PAIRED_GRID)
    axes = grid.subplots(sharey=True)
    fig.text(.01, .943, "F", fontsize=16, weight="bold")
    fig.text(.048, .943, "Pathway neighborhoods in individual tumors", fontsize=16, weight="bold")
    handles = [
        Line2D([], [], lw=.9, marker="o", ms=3, color=probe.BLUE, alpha=.42, label="One tumor, paired"),
        Line2D([], [], lw=1.7, marker="o", ms=5, color=probe.BLUE, label="Mean of the featured cancer"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.042, .893),
               ncol=2, frameon=False, columnspacing=1.5, handletextpad=.5)

    for i, (ax, (cancer, key, tissue, pathway)) in enumerate(zip(axes, (probe.KICH_EXAMPLE, probe.KIRC_EXAMPLE))):
        group = data["groups"][i]
        if group["cancer"] != cancer:
            raise ValueError(f"Unexpected cancer in panel {i}")
        mean = group["mean"]
        if measurements is not None:
            probe.draw_paired_scores(ax, measurements[i], data["labels"])
        else:
            ax.plot([0, 1], mean, color=probe.BLUE, marker="o", ms=6, lw=1.75, zorder=4)
            ax.set_xticks([0, 1], data["labels"])
            ax.set_ylim(data["ylim"])
            ax.yaxis.set_major_locator(MaxNLocator(6))
            probe.style_axis(ax, grid_axis="y")
            ax.patch.set_alpha(0)
        ax.set_xlim(-.28, 1.28)
        for x, value, offset, alignment in zip(range(2), mean, (-26, 26), ("right", "left")):
            ax.annotate(f"{value:+.2f}", (x, value), xytext=(offset, 0), textcoords="offset points",
                        ha=alignment, va="center", color=probe.BLUE, weight="bold", fontsize=9)
        ax.set_title(f"{pathway} in {cancer}", loc="left", fontsize=11.5, weight="bold", pad=20)
        ax.text(0, 1.022, f"{tissue} ({key[0]})", transform=ax.transAxes,
                va="bottom", fontsize=9, color=probe.GRAY)
        ax.tick_params(axis="y", labelleft=True)
        ax.axhline(0, color=probe.GRAY, ls=":", lw=.75, alpha=.65)
    axes[0].set_ylabel("Excess same-pathway neighbors\nrelative to other cancers", labelpad=7)
    if measurements is None:
        layer = fig.add_axes((0, 0, 1, 1), zorder=-1)
        layer.imshow(plt.imread(DATA / "1f_paired_marks.png"), extent=(0, 1, 0, 1), aspect="auto",
                     interpolation="none")
        layer.set_axis_off()
    return fig


def write_marks(fig):
    """Render only the originally plotted tumor marks as a single anonymous image."""
    from matplotlib.collections import PathCollection
    from matplotlib.lines import Line2D
    from plot_inputs import DATA
    for artist in [*fig.texts, *fig.legends]:
        artist.set_visible(False)
    for ax in fig.axes:
        ax.set_axis_off()
        for artist in ax.get_children():
            paired_line = isinstance(artist, Line2D) and artist.get_alpha() == .20
            paired_point = isinstance(artist, PathCollection) and artist.get_alpha() == .40
            artist.set_visible(paired_line or paired_point)
    fig.savefig(DATA / "1f_paired_marks.png", format="png", dpi=220, transparent=True)


def run_pathway_panel(panel, source_name, description):
    """Load authorized probe measurements, or use the compact public plotting inputs."""
    from plot_inputs import MODE, plot_input
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, default=FIGURE_ROOT / "figures" / f"{panel}.pdf")
    parser.add_argument("--check", action="store_true", help="Verify plotted values against the saved measurements.")
    args = parser.parse_args()
    pdf = args.output.resolve()
    if pdf.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF filename")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{panel}-", dir=pdf.parent) as temporary:
        work = Path(temporary)
        os.environ.setdefault("MPLCONFIGDIR", str(work / "matplotlib"))
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(TRAJECTORY_CODE))
        import matplotlib.pyplot as plt
        probe = import_module("fdx_m1000_576k_study.plot_cancer_pathway_gains")
        style = {"font.family": "DejaVu Sans", "font.size": 9, "text.color": probe.INK,
                 "axes.labelcolor": probe.INK, "xtick.color": probe.GRAY, "ytick.color": probe.INK,
                 "pdf.fonttype": 42}
        if panel == "1f":
            import figure_type
            style.update(figure_type.MPL)
        with plt.rc_context(style):
            private_figure = None

            def prepare():
                nonlocal private_figure
                import paper_redraw
                source = paper_redraw.PaperSource()
                record = next(f for f in paper_redraw.manifest()["figures"] if f["name"] == source_name)
                with source.stage(work, paper_redraw.required_members([record])) as root:
                    # The calculation resolves probe files relative to the installed source module.
                    historical = probe.STUDY, probe.PREPARED
                    biology = import_module("fdx_m1000_576k_study.plot_learned_biology")
                    original_study = biology.STUDY
                    try:
                        biology.STUDY = probe.STUDY = root / "fdx_m1000_576k_study"
                        probe.PREPARED = root / "fdx_axis_study" / "prepared"
                        folders, _ = probe.probe_inputs()
                        steps = tuple(int(folder.parent.name.split("_")[-1]) for folder in folders)
                        if list(steps) != record["checkpoint_steps"]:
                            raise ValueError(f"Unexpected checkpoints for {source_name}")
                        settings = json.loads((probe.STUDY / "plan.json").read_text())["settings"]
                        epoch_labels = [f"Epoch {step / settings['steps_per_epoch']:g}" for step in steps]
                        scores, labels, weights = probe.saved_scores(folders, steps)
                        contrast = probe.changes_by_cancer(scores, labels)
                        if panel == "supp2":
                            data = {"cancers": probe.CANCERS, "keys": probe.KEYS, "contrast": contrast.tolist()}
                            if args.check:
                                from trajectory_values import verify_cancer_pathways
                                check_fig = import_module("supp2").draw_panel(probe, data)
                                try:
                                    verify_cancer_pathways(source_name, root, folders, check_fig)
                                finally:
                                    plt.close(check_fig)
                            return data
                        data, measurements = example_values(probe, scores, labels, weights, contrast, epoch_labels)
                        private_figure = draw_panel(probe, data, measurements)
                        data["ylim"] = list(private_figure.axes[0].get_ylim())
                        if MODE == "prepare":
                            write_marks(private_figure)
                            plt.close(private_figure)
                        elif args.check:
                            from trajectory_values import verify_cancer_pathways
                            verify_cancer_pathways(source_name, root, folders, private_figure)
                        return data
                    finally:
                        probe.STUDY, probe.PREPARED = historical
                        biology.STUDY = original_study

            data = plot_input(panel, prepare)
            if panel == "supp2":
                fig = import_module("supp2").draw_panel(probe, data)
            elif MODE == "redraw":
                fig = draw_panel(probe, data)
            else:
                fig = private_figure
            try:
                if args.check:
                    print(f"Checked {panel} / {source_name}")
                else:
                    staged = work / pdf.name
                    if panel == "1f":
                        figure_type.format_mpl(fig, standalone=True)
                    fig.savefig(staged, dpi=220, metadata={"CreationDate": None})
                    if panel == "1f":
                        figure_type.finish_panel(staged, "F", mpl=True)
                    staged.replace(pdf)
            finally:
                plt.close(fig)


if __name__ == "__main__":
    run_pathway_panel("1f", SOURCE, __doc__)
