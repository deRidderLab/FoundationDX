"""Prepare and redraw the two selected probe figures from frozen measurements."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from collections import defaultdict
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
AXIS = ROOT / "probes/pretraining_comparisons/three_probe_comparisons"
TRAJECTORY = ROOT / "probes/m1000_trajectory"
SELECTED = "three_probes_probe2_between_0_to_576000"
LAYOUT = Path(__file__).with_name("pretraining_comparisons_layout.json")
TABLE = AXIS / "plotted_values.csv"


def axis_module():
    spec = importlib.util.spec_from_file_location("axis_overlay", AXIS / "plot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare():
    # The historical reader checks every contributing source against the export inventory.
    axes, models, values, _ = axis_module().read_sources()
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=next(iter(values.values())).keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values[k] for k in sorted(values))
    if out.getvalue().encode() != TABLE.read_bytes():
        raise ValueError("Axis values differ from the frozen paper CSV")
    layout = {"axes": axes, "models": models, "table_sha256": hashlib.sha256(TABLE.read_bytes()).hexdigest()}
    LAYOUT.write_text(json.dumps(layout, indent=2, sort_keys=True) + "\n")


def draw_axis(output):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    layout = json.loads(LAYOUT.read_text())
    if hashlib.sha256(TABLE.read_bytes()).hexdigest() != layout["table_sha256"]:
        raise ValueError("Changed pretraining comparison measurements")
    axes, models = layout["axes"], layout["models"]
    groups = defaultdict(list)
    keys = set()
    with TABLE.open(newline="") as src:
        for row in csv.DictReader(src):
            row["step"] = int(row["step"])
            for name in ("value", "lower", "upper"):
                if row[name] != "":
                    row[name] = float(row[name])
                    if not math.isfinite(row[name]):
                        raise ValueError("Invalid pretraining comparison measurement")
            key = row["arm"], row["panel"], row["metric"]
            identity = (*key, row["step"])
            if identity in keys:
                raise ValueError("Duplicate pretraining comparison measurement")
            keys.add(identity)
            groups[key].append(row)
    if (len(axes), len(models), len(keys)) != (9, 15, 810) or axes[-1]["axis"] != "embedding_width":
        raise ValueError("Unexpected width comparison or axis coverage")
    for group in groups.values():
        group.sort(key=lambda r: r["step"])
    mod = axis_module()
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42})
    name = "pretraining_comparisons_three_probes.pdf"
    with PdfPages(output / name, metadata={"Title":"Three probes across single-slot PMA pretraining models"}) as pdf:
        for axis in axes:
            mod.draw_axis(plt, pdf, axis, models, groups)
    return output / name


def redraw(output):
    from PIL import Image, ImageChops, ImageStat

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"), XDG_CACHE_HOME=str(work / "cache"),
                          SOURCE_DATE_EPOCH="0", PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-B", str(TRAJECTORY/"code/three_probe_summary.py"), "--output", str(work)]
        subprocess.run(cmd, check=True)
        with Image.open(TRAJECTORY / "figures" / (SELECTED + ".png")) as paper, Image.open(work / (SELECTED + ".png")) as copy:
            if paper.size != copy.size:
                raise ValueError("Trajectory plot dimensions changed")
            diff = ImageStat.Stat(ImageChops.difference(paper.convert("RGB"), copy.convert("RGB")))
            mean_difference = sum(diff.mean) / 3
        # The source plotter also compares every plotted numeric layer with the original fixture.
        if mean_difference > 2.0:
            raise ValueError(f"Trajectory rendering differs by {mean_difference:.3f} RGB levels")
        for ext in (".pdf", ".png"):
            shutil.copyfile(work/(SELECTED+ext), output/(SELECTED+ext))
        result = draw_axis(work)
        shutil.copyfile(result, output/result.name)
        print(json.dumps({"trajectory_positions":84, "trajectory_rgb_mean_difference":mean_difference,
                          "axis_pages":9, "axis_measurements":810,
                          "axis_pdf_byte_identical":result.read_bytes() == (AXIS/result.name).read_bytes()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Check the published axis values against the hydrated source export")
    draw = commands.add_parser("redraw")
    draw.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        redraw(args.output.resolve())


if __name__ == "__main__":
    main()
