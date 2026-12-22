"""Verify and redraw the ten pages of Supplementary Figure 1 from frozen measurements."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figure_scripts"
TRAJECTORY = ROOT / "probes/m1000_trajectory"
SELECTED = "two_probes_0_to_576000"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def supplement_module():
    return load_module("probe_supplement", FIGURES / "scripts/supp1.py")


def prepare():
    supplement = supplement_module()
    plot = supplement.comparison_module()
    if supplement.source_inputs(plot) != supplement.load_inputs(plot, FIGURES / "plot_data"):
        raise ValueError("Source measurements differ from the frozen Supplementary Figure 1 inputs")
    print("Verified 588 trajectory and 630 comparison measurements against the source aggregates")


def draw_trajectory(output):
    """Redraw the original page-one PDF and PNG for the separate trajectory catalog."""
    paper = load_module("paper_figures", FIGURES / "paper.py")
    paper.verify_inputs(["supp1"])
    data = json.loads((FIGURES / "plot_data/supp1.json").read_bytes())
    plot = supplement_module()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = (SELECTED + ".pdf", SELECTED + ".png")
    with tempfile.TemporaryDirectory(dir=output, prefix=".trajectory-") as directory:
        work = Path(directory)
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"), XDG_CACHE_HOME=str(work / "cache"))
        plot.save_trajectory(data, work / names[0], png_output=work / names[1])
        for name in names:
            (work / name).replace(output / name)
    return tuple(output / name for name in names)


def redraw(output):
    paper = load_module("paper_figures", FIGURES / "paper.py")
    paper.verify_inputs(["supp1"])
    supplement = supplement_module()
    plot = supplement.comparison_module()
    data, payload, layout = supplement.load_inputs(plot, FIGURES / "plot_data")
    pdf, png = output / "supp1.pdf", output / (SELECTED + ".png")
    if pdf.resolve() == FIGURES / "figures/supp1.pdf":
        raise ValueError("Choose a redraw directory separate from the published figures")
    supplement.save_supplement(pdf, plot, data, payload, layout, png_output=png)
    results = {
        "supp1_pages": 1 + len(layout["axes"]),
        "supp1_pdf_byte_identical": pdf.read_bytes() == (FIGURES / "figures/supp1.pdf").read_bytes(),
        "trajectory_positions": len(data["planned_steps"]),
        "trajectory_measurements": len(data["probes"]),
        "axis_pages": len(layout["axes"]),
        "axis_measurements": len(payload.splitlines()) - 1,
    }
    reference = TRAJECTORY / "figures" / png.name
    if reference.is_file():
        from PIL import Image, ImageChops, ImageStat

        with Image.open(reference) as paper, Image.open(png) as copy:
            if paper.size != copy.size:
                raise ValueError("Trajectory plot dimensions changed")
            diff = ImageStat.Stat(ImageChops.difference(paper.convert("RGB"), copy.convert("RGB")))
            mean_difference = sum(diff.mean) / 3
        if mean_difference > 2.0:
            raise ValueError(f"Trajectory rendering differs by {mean_difference:.3f} RGB levels")
        results["trajectory_rgb_mean_difference"] = mean_difference
    print(json.dumps(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Verify the frozen supplement against the hydrated source aggregates")
    draw = commands.add_parser("redraw")
    draw.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        redraw(args.output.resolve())


if __name__ == "__main__":
    main()
