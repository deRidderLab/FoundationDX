"""Draw the three-probe between-CMS figure with only the best epoch marked."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from paper_redraw import STUDY, TRAJECTORY, trajectory_summary
from trajectory_values import capture


ORIGINAL = "four_probes_probe2_between_0_to_576000"
REVISED = "three_probes_probe2_between_0_to_576000"
RETAINED = (0, 1, 2, 3, 5, 6)


def remove_recovery_panel(fig):
    axes = list(fig.axes)
    positions = [ax.get_position().frozen() for ax in axes]
    if len(axes) != 7 or "ssGSEA recovery" not in axes[4].get_title(loc="left"):
        raise ValueError("Unexpected source panel layout")
    axes[4].remove()
    width, height = fig.get_size_inches()
    # Close exactly the space between the tops of the omitted and following row.
    removed = (positions[4].y1 - positions[5].y1) * height
    new_height = height - removed
    fig.set_size_inches(width, new_height)
    for index in RETAINED:
        ax, box = axes[index], positions[index]
        bottom = box.y0 * height - (removed if index < 4 else 0)
        ax.set_position([box.x0, bottom / new_height, box.width, box.height * height / new_height])
    for index, letter in ((5, "E"), (6, "F")):
        title = axes[index].get_title(loc="left")
        axes[index].set_title(letter + title[1:].replace("Probe 4", "Probe 3"), loc="left",
                              fontsize=11, fontweight="bold", color="#18324D", pad=12)
    for item in fig.texts:
        x, y = item.get_position()
        item.set_position((x, (y * height - (removed if y > positions[4].y1 else 0)) / new_height))
        item.set_text(item.get_text().replace("four probes", "three probes"))


def remove_subtitles_and_footer(fig):
    title, *notes = fig.texts
    if not title.get_text().startswith("M1000 128D:") or len(notes) != 6:
        raise ValueError("Unexpected trajectory title and notes")
    for note in notes:
        note.remove()

    # Keep panel sizes and inter-panel distances in inches. Reclaim only the
    # top and bottom space previously occupied by the six lines.
    width, height = fig.get_size_inches()
    boxes = [ax.get_position().frozen() for ax in fig.axes]
    bottom = min(box.y0 for box in boxes) * height
    top = max(box.y1 for box in boxes) * height
    lower_margin, upper_margin = 0.57, 0.94
    new_height = top - bottom + lower_margin + upper_margin
    fig.set_size_inches(width, new_height)
    for ax, box in zip(fig.axes, boxes):
        y = box.y0 * height - bottom + lower_margin
        ax.set_position([box.x0, y / new_height, box.width, box.height * height / new_height])
    title.set_y(1 - 0.42 / new_height)


def mark_best_epoch(fig, best_step):
    import numpy as np
    # Match the complete source drawing before changing its annotations.
    layers = {}
    capture(fig, layers, [])
    reference = TRAJECTORY / "results/figure_verification" / (ORIGINAL + ".npz")
    with np.load(reference) as source:
        if set(layers) != set(source.files):
            raise ValueError("Plotted layers differ from the original panels")
        for key in layers:
            np.testing.assert_array_equal(layers[key], source[key], err_msg=key)

    from matplotlib.collections import PathCollection
    for ax in fig.axes:
        # axvline uses data coordinates in x and axes coordinates in y.
        # The bootstrap intervals are separate LineCollections in data coordinates.
        for line in list(ax.lines):
            if line.get_transform() is ax.get_xaxis_transform():
                line.remove()
        for stars in ax.findobj(PathCollection):
            offsets = stars.get_offsets()
            best = offsets[offsets[:, 0] == best_step]
            if len(best) != 1:
                raise ValueError(f"Expected one star at step {best_step} per series")
            stars.set_offsets(best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TRAJECTORY / "figures")
    output = parser.parse_args().output.resolve()
    data = json.loads((TRAJECTORY / "results/exports/576k/results.json").read_text())
    best_step = data["training"]["best_step"]
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".three-probe-") as work:
        root = Path(work)
        os.environ["MPLCONFIGDIR"] = str(root / "matplotlib")
        os.environ["XDG_CACHE_HOME"] = str(root / "cache")
        os.environ["MPLBACKEND"] = "Agg"
        os.environ["SOURCE_DATE_EPOCH"] = str(int(data["time"]))
        import matplotlib.pyplot as plt
        with plt.rc_context({"pdf.fonttype": 42}), trajectory_summary(root) as draw:
            # The prior study owns the line styles, intervals, labels and markers.
            # Apply the paper layout once, just before its original PNG/PDF writer.
            module = sys.modules[draw.__module__]
            save = module.save_figure

            def save_revision(fig, path):
                mark_best_epoch(fig, best_step)
                remove_subtitles_and_footer(fig)
                save(fig, path)
                remove_recovery_panel(fig)
                save(fig, path.with_name(REVISED))

            with patch.object(module, "save_figure", save_revision):
                draw(data, 576000, "between")
        for ext in ("png", "pdf"):
            name = f"{REVISED}.{ext}"
            (root / STUDY / "figures" / name).replace(output / name)


if __name__ == "__main__":
    main()
