#!/usr/bin/env python3
"""Redraw paper figures or rebuild their public plotting inputs from authorized study files."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from statistics import mean
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
REFERENCE = ROOT / "figures"
DATA = ROOT / "plot_data"
INDEX = ROOT / "index.csv"
ASSEMBLY_SCRIPT = "scripts/assemble_figures.py"
TCGA_COMPARISON_PANELS = ("2c", "2d", "2e")
ABLATION_REFERENCES = {
    "supp14_external_auc": "4b_cohorts",
    "supp14_external_cindex": "supp10_cohorts",
    "supp14_lodo_auc": "4e_cohorts",
    "supp14_lodo_cindex": "supp13_cindex_cohorts",
}
COHORT_PAGE_IDS = {"supp13": ("supp13_auc", "supp13_cindex"), "supp14": tuple(ABLATION_REFERENCES)}


def records():
    with INDEX.open(encoding="utf-8", newline="") as stream:
        return {r["panel"]: r for r in csv.DictReader(stream)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_average(values, expected, context):
    if not values or not math.isclose(mean(map(float, values)), float(expected), abs_tol=1e-12):
        raise ValueError(f"{context}: the plotted mean disagrees with the matched evaluation rows")


def verify_survival_values(panel, directory):
    def table(name, source=panel):
        return read_csv(directory / f"{source}_{name}.csv")

    if panel in ("1a", "1b", "4a", "supp7", "supp8", "supp9"):
        audit, bars, points = table("audit"), table("bars"), table("points")
        metric = "cindex" if panel in ("supp7", "supp8", "supp9") else "auc"
        if any(float(p["x"]) != int(p["setting"]) for p in points):
            raise ValueError(f"{panel}: fold and cohort points must be centered on their bar")
        if metric == "cindex":
            for r in audit:
                pairs = int(r["comparable_pairs"])
                concordant, discordant, tied = (int(r[k]) for k in ("concordant", "discordant", "tied_risk"))
                if (r["status"] != "ok" or pairs <= 0 or min(concordant, discordant, tied) < 0
                        or concordant + discordant + tied != pairs
                        or not math.isclose((concordant + .5 * tied) / pairs, float(r[metric]), abs_tol=1e-12)):
                    raise ValueError(f"{panel}: concordance disagrees with pair counts for {r['test_set']}")
        for bar in bars:
            matched = [r for r in audit if r["cancer"] == bar["cancer"] and r["setting"] == bar["setting"]
                       and r["status"] == "ok"]
            drawn = [r for r in points if r["cancer"] == bar["cancer"] and r["setting"] == bar["setting"]]
            if (int(bar["n_test_sets"]) != len(drawn)
                    or [(r["test_set"], r[metric]) for r in matched] != [(r["test_set"], r[metric]) for r in drawn]):
                raise ValueError(f"{panel}: points and eligible test sets differ")
            check_average([r[metric] for r in matched], bar[metric], panel)
    elif panel in TCGA_COMPARISON_PANELS:
        pairs, folds = table("pairs"), table("folds")
        axes, = table("axes")
        lower, upper = float(axes["minimum"]), float(axes["maximum"])
        if not lower == -upper < 0:
            raise ValueError(f"{panel}: expected a symmetric delta axis around zero")
        if len(pairs) != 25 or len(set(r["cancer"] for r in pairs)) != 25:
            raise ValueError(f"{panel}: expected one displayed pair for each of 25 cancers")
        for row in pairs:
            delta = float(row["bilinear_auc"]) - float(row["comparator_auc"])
            if not lower <= delta <= upper:
                raise ValueError(f"{panel}: TD-AUC difference for {row['cancer']} exceeds the shared axis")
            scores = [r for r in folds if r["cancer"] == row["cancer"] and r["status"] == "ok"]
            for is_bilinear, column in ((True, "bilinear_auc"), (False, "comparator_auc")):
                values = [r["auc"] for r in scores if ("bilinear" in r["source_model"]) == is_bilinear]
                if len(values) != int(row["eligible_folds"]):
                    raise ValueError(f"{panel}: eligible fold count differs for {row['cancer']}")
                check_average(values, row[column], panel)
    elif panel in ("4b", "4c", "4d", "4e", "supp10", "supp11", "supp12", "supp13"):
        for source in COHORT_PAGE_IDS.get(panel, (panel,)):
            cohorts, rows = table("cohorts", source), table("rows", source)
            if any("comparable_pairs" in row and int(row["comparable_pairs"]) <= 0 for row in cohorts):
                raise ValueError(f"{source}: C-index requires comparable pairs for every cohort")
            model_columns = [c for c in rows[0] if c not in ("cancer", "label", "y", "is_mean")]
            for row in rows:
                matched = [c for c in cohorts if c["cancer"] == row["cancer"]]
                if row["is_mean"] == "FALSE":
                    matched = [c for c in matched if c["label"] == row["label"]]
                    if len(matched) != 1:
                        raise ValueError(f"{source}: expected one held-out cohort for {row['label']}")
                for model in model_columns:
                    check_average([c[model] for c in matched], row[model], source)
    elif panel == "supp14":
        verify_ablation_values(directory)


def verify_tcga_alignment(directory):
    def reference(panel):
        axes = read_csv(directory / f"{panel}_axes.csv")
        pairs = read_csv(directory / f"{panel}_pairs.csv")
        folds = read_csv(directory / f"{panel}_folds.csv")
        cancer_rows = sorted((r["cancer"], r["bilinear_auc"], r["label"], r["eligible_folds"]) for r in pairs)
        bilinear_folds = [r for r in folds if "bilinear" in r["source_model"]]
        return axes, cancer_rows, bilinear_folds

    left, *others = TCGA_COMPARISON_PANELS
    expected = reference(left)
    for panel in others:
        if reference(panel) != expected:
            raise ValueError(f"{panel}: bilinear scores, fold support, or delta limits differ from {left}")


def verify_ablation_values(directory):
    models = ("m1000", "mean_pooling", "max_pooling", "epoch0", "random_projection")
    for source, reference in ABLATION_REFERENCES.items():
        cohorts = read_csv(directory / f"{source}.csv")
        previous = read_csv(DATA / f"{reference}.csv")
        keys = [(row["cancer"], row["cohort"]) for row in cohorts]
        if len(set(keys)) != len(keys) or keys != [(row["cancer"], row["cohort"]) for row in previous]:
            raise ValueError(f"{source}: cohort roster differs from {reference}")
        is_auc = source.endswith("_auc")
        metadata = ("label", "endpoint", "time_unit", "n_patients", "n_events")
        metadata += ("training_dataset",) if "_external_" in source else ("heldout_group", "n_training")
        metadata += ("horizon", "cases", "controls", "target_controls", "control_fraction") if is_auc else (
            "comparable_pairs",)
        for row, expected in zip(cohorts, previous, strict=True):
            context = f"{source}/{row['cohort']}"
            if any(row[field] != expected[field] for field in metadata):
                raise ValueError(f"{context}: cohort metadata differs from {reference}")
            if is_auc and min(int(row["cases"]), int(row["controls"])) < 10:
                raise ValueError(f"{context}: TD-AUC requires at least ten cases and ten controls")
            if not is_auc and int(row["comparable_pairs"]) <= 0:
                raise ValueError(f"{context}: C-index requires comparable pairs")
            scores = {model: float(row[model]) for model in models}
            if any(not 0 <= score <= 1 for score in scores.values()):
                raise ValueError(f"{context}: invalid survival score")
            if not math.isclose(scores["m1000"], float(expected["m1000"]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{context}: pretrained bilinear score differs from {reference}")
            for model in models[1:]:
                if not math.isclose(scores["m1000"] - scores[model], float(row[f"delta_{model}"]),
                                    rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"{context}: paired difference disagrees with scores for {model}")


def verify_inputs(panels, directory=DATA):
    index = records()
    manifest = read_csv(ROOT / "checksums.csv")
    entries = {item["file"]: item for item in manifest}
    if len(entries) != len(manifest):
        raise ValueError("Duplicate filename in the figure checksum manifest")
    if set(panels) == set(index):
        declared = {r["reference_pdf"] for r in index.values()}
        declared.update(p for r in index.values() for p in r["plot_inputs"].split(";") if p)
        shipped = {p.relative_to(ROOT).as_posix() for p in [*REFERENCE.glob("*.pdf"), *DATA.iterdir()] if p.is_file()}
        if declared != shipped or declared != set(entries):
            raise ValueError("The figure index, published files and checksum manifest disagree")
    for panel in panels:
        record = index[panel]
        inputs = list(filter(None, record["plot_inputs"].split(";")))
        for filename in [record["reference_pdf"], *inputs]:
            if filename not in entries:
                raise ValueError(f"{panel}: missing checksum for {filename}")
            relative = Path(filename)
            path = directory / relative.name if relative.parts[0] == "plot_data" else ROOT / relative
            item = entries[filename]
            if path.stat().st_size != int(item["size_bytes"]) or digest(path) != item["sha256"]:
                raise ValueError(f"{panel}: checksum mismatch for {path}")
        verify_survival_values(panel, directory)
    if set(TCGA_COMPARISON_PANELS).issubset(panels):
        verify_tcga_alignment(directory)


def run_panel(record, action, output, work, rscript):
    script = ROOT / record["script"]
    panel = record["panel"]
    if record["status"] == "supplied_artwork":
        shutil.copyfile(ROOT / record["reference_pdf"], output / f"{panel}.pdf")
        return
    if record["script"] == ASSEMBLY_SCRIPT:
        cmd = [sys.executable, "-B", str(script), panel.removeprefix("Figure"), "--output", str(output)]
    elif script.suffix == ".R":
        cmd = [rscript, "--vanilla", str(script)]
    else:
        cmd = [sys.executable, "-B", str(script)]
        if panel not in ("1d", "2b"):
            cmd += ["--output", str(output / f"{panel}.pdf" if action == "redraw" else work / f"{panel}.pdf")]
    env = dict(os.environ, M1000_FIGURE_MODE=action, M1000_FIGURE_DATA=str(output if action == "prepare" else DATA),
               M1000_FIGURE_OUTPUT=str(output),
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"),
               XDG_CACHE_HOME=str(work / "cache"), TMPDIR=str(work),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    subprocess.run(cmd, check=True, env=env)


def compare_pdf(reference, redraw, work, gs, expected_pages=1):
    """Compare every rasterized page at fixed resolution, independent of PDF metadata."""
    from PIL import Image, ImageChops, ImageStat

    images = []
    spans = []
    for label, src in (("saved", reference), ("redraw", redraw)):
        directory = work / label
        directory.mkdir()
        subprocess.run([gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dTextAlphaBits=4",
                        "-dGraphicsAlphaBits=4", "-sDEVICE=png16m", "-r110",
                        "-sOutputFile=" + str(directory / "%03d.png"), str(src)], check=True)
        images.append(sorted(directory.glob("*.png")))
        text = subprocess.check_output([gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE",
                                        "-sDEVICE=txtwrite", "-dTextFormat=0", "-sOutputFile=-", str(src)])
        pages = ET.fromstring(b"<pages>" + text + b"</pages>")
        spans.append([
            Counter("".join(c.attrib["c"] for c in span.findall("char")).strip() for span in page.iter("span"))
            for page in pages.findall("page")
        ])
    if any(len(side) != expected_pages for side in images + spans):
        raise ValueError(f"{reference.name}: expected {expected_pages} page(s) in both PDFs")
    if not all(spans[0]) or spans[0] != spans[1]:
        raise ValueError(f"{reference.name}: the reference and redrawn labels or displayed values differ")
    mean_rgb = []
    changed = []
    for page, (saved, rendered) in enumerate(zip(*images), start=1):
        with Image.open(saved) as a, Image.open(rendered) as b:
            if a.size != b.size:
                raise ValueError(f"{reference.name}: page {page} sizes differ: {a.size} vs {b.size}")
            diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
            mean_rgb.append(sum(ImageStat.Stat(diff).mean) / 3)
            changed.append(sum(diff.convert("L").histogram()[21:]) / (a.width * a.height))
    return dict(text_spans=sum(sum(page.values()) for page in spans[0]), mean_absolute_rgb=max(mean_rgb),
                fraction_luminance_difference_over_20=max(changed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "redraw", "verify", "prepare", "verify-inputs"))
    parser.add_argument("panels", nargs="*", help="Panel or assembled figure IDs (default: all applicable items)")
    parser.add_argument("--output", type=Path, help="Destination for generated PDFs or freshly prepared inputs")
    parser.add_argument("--rscript", default=os.environ.get("RSCRIPT", "Rscript"))
    parser.add_argument("--gs", default=os.environ.get("GS", "gs"))
    args = parser.parse_args()
    index = records()
    panels = args.panels or [p for p, r in index.items() if args.action != "prepare" or r["status"] == "available"]
    missing = set(panels) - set(index)
    if missing:
        parser.error(f"Unavailable panels: {sorted(missing)}")
    if args.action == "prepare" and any(index[p]["status"] != "available" for p in panels):
        parser.error("prepare builds plotting tables for the data-derived panels; use redraw for assemblies or artwork")
    if args.action == "list":
        for panel in panels:
            print(panel, index[panel]["description"], sep="\t")
        return
    if args.action == "verify-inputs":
        verify_inputs(panels, args.output or DATA)
        print(f"Verified the PDF and plot-input hashes for {len(panels)} panels.")
        return
    if args.output is None:
        parser.error("--output is required; choose a directory for the new files")
    output = args.output.resolve()
    if output in (DATA, REFERENCE):
        parser.error("--output must be separate from the checked-in reference PDFs and plotted inputs")
    output.mkdir(parents=True, exist_ok=True)
    if args.action != "prepare":
        verify_inputs(panels)
    if any(index[p]["script"].endswith(".R") for p in panels) and not shutil.which(args.rscript):
        parser.error("Rscript could not be found; set RSCRIPT to the R executable")
    if args.action == "verify" and any(index[p]["status"] != "supplied_artwork" for p in panels) and not shutil.which(args.gs):
        parser.error("Ghostscript could not be found; set GS to the gs executable")
    results = {}
    failed = []
    for panel in panels:
        print(f"{args.action}: {panel}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f".{panel}-", dir=output) as temp:
            work = Path(temp)
            run_panel(index[panel], "prepare" if args.action == "prepare" else "redraw", output, work, args.rscript)
            if args.action == "verify":
                if index[panel]["status"] == "supplied_artwork":
                    if digest(output / f"{panel}.pdf") != digest(ROOT / index[panel]["reference_pdf"]):
                        raise ValueError(f"{panel}: supplied artwork copy differs from its source")
                    results[panel] = {"status": "supplied_artwork", "sha256": digest(output / f"{panel}.pdf")}
                    continue
                expected_pages = len(COHORT_PAGE_IDS.get(panel, (panel,)))
                metrics = compare_pdf(REFERENCE / f"{panel}.pdf", output / f"{panel}.pdf",
                                      work, args.gs, expected_pages)
                results[panel] = metrics
                print(json.dumps(metrics), flush=True)
                # Cairo and FreeType releases can place glyphs a fraction of a point apart.
                # Match all text exactly and bound visual changes across the full page at 110 dpi.
                if metrics["mean_absolute_rgb"] > 1.25 or metrics["fraction_luminance_difference_over_20"] > .012:
                    failed.append(panel)
    if args.action == "verify":
        (output / "verification.json").write_text(json.dumps(results, indent=2) + "\n")
        if failed:
            raise SystemExit(f"Reference image comparison failed for {', '.join(failed)}")


if __name__ == "__main__":
    main()
