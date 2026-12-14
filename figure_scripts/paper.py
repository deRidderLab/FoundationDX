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
TCGA_MODEL_COLUMNS = {
    "m1000_step558000_bilinear": "bilinear_auc",
    "raw_coxnet_fixed": "coxnet_auc",
    "bulkrnabert_mlp_cox": "bulkrnabert_auc",
    "m1000_step558000_mean": "mean_pooling_auc",
    "bulkformer_mean_cox": "bulkformer_auc",
}
ABLATION_REFERENCES = {
    "supp14_external_auc": "4b_cohorts",
    "supp14_external_cindex": "supp10_cohorts",
    "supp14_lodo_auc": "4e_cohorts",
    "supp14_lodo_cindex": "supp13_cindex_cohorts",
}
COHORT_PAGE_IDS = {"supp13": ("supp13_auc", "supp13_cindex"), "supp14": tuple(ABLATION_REFERENCES)}


def records():
    with INDEX.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {row["panel"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate panel ID in the figure index")
    return result


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_average(values, expected, context):
    if not values or not math.isclose(mean(map(float, values)), float(expected), abs_tol=1e-12):
        raise ValueError(f"{context}: the plotted mean disagrees with the matched evaluation rows")


def verify_transfer_comparison(directory):
    models = {"Coxnet": "raw_coxnet_fixed", "BulkRNABERT": "bulkrnabert_mlp_cox", "BulkFormer": "bulkformer_mean_cox"}
    metadata = ("endpoint", "time_unit", "n_patients", "n_events", "horizon", "cases", "controls")

    cancer_names = {"COAD": "Colon", "SARC": "Soft tissue sarcoma", "SKCM": "Melanoma"}
    external_counts = {"Colon": 4, "Soft tissue sarcoma": 6, "Melanoma": 7}
    reference = {}
    expected_auc = {}
    model_names = {source: name for name, source in models.items()}
    for fold in read_csv(DATA / "2c_folds.csv"):
        model = model_names.get(fold["source_model"])
        if model and fold["cancer"] in cancer_names:
            key = (cancer_names[fold["cancer"]], "1", fold["test_set"])
            if fold["status"] != "ok":
                raise ValueError(f"2c: missing reference fold for {key}")
            reference[key] = fold
            expected_auc[model, key] = float(fold["auc"])
    for model, column, panel in (("Coxnet", "coxnet", "4b"), ("BulkRNABERT", "bulkrnabert", "4c"),
                                 ("BulkFormer", "bulkformer", "4d")):
        for cohort in read_csv(DATA / f"{panel}_cohorts.csv"):
            if cohort["cancer"] in external_counts:
                for setting, suffix in (("2", "none"), ("3", "combat")):
                    key = (cohort["cancer"], setting, cohort["cohort"])
                    reference[key] = cohort
                    expected_auc[model, key] = float(cohort[f"{column}_{suffix}"])
    roster_counts = Counter((cancer, setting) for cancer, setting, _ in reference)
    for cancer, count in external_counts.items():
        if [roster_counts[cancer, s] for s in ("1", "2", "3")] != [5, count, count]:
            raise ValueError(f"1b: incomplete fold or cohort roster for {cancer}")

    scores = read_csv(directory / "1b_audit.csv")
    seen = Counter()
    for row in scores:
        model = row["model"]
        key = (row["cancer"].replace("\n", " "), row["setting"], row["test_set"])
        seen[model, key] += 1
        correction = "combat_transductive" if row["setting"] == "3" else "none"
        auc = float(row["auc"])
        if (key not in reference or model not in models or row["source_model"] != models[model]
                or row["status"] != "ok" or row["correction"] != correction or not 0 <= auc <= 1
                or min(int(row["cases"]), int(row["controls"])) < 10
                or any(row[field] != reference[key][field] for field in metadata)):
            raise ValueError(f"1b: model, outcomes or held-out horizon differ for {model} in {key}")
        if (model, key) in expected_auc and not math.isclose(auc, expected_auc[model, key], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"1b: {model} TD-AUC disagrees with the matched evaluation in {key}")
    if seen != Counter((model, key) for model in models for key in reference):
        raise ValueError("1b requires the same 49 distinct test sets or arms for all three models")


def check_concordance(row, panel):
    pairs = int(row["comparable_pairs"])
    concordant, discordant, tied = (int(row[k]) for k in ("concordant", "discordant", "tied_risk"))
    if (row["status"] != "ok" or pairs <= 0 or min(concordant, discordant, tied) < 0
            or concordant + discordant + tied != pairs
            or not math.isclose((concordant + .5 * tied) / pairs, float(row["cindex"]), rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f"{panel}: concordance disagrees with pair counts for {row['model']} in {row['test_set']}")


def verify_transfer_concordance(directory):
    scores = read_csv(directory / "supp7_audit.csv")
    companion = read_csv(DATA / "1b_audit.csv")
    fields = ("cancer", "model", "setting", "test_set", "source_model", "correction",
              "endpoint", "time_unit", "n_patients", "n_events")

    def roster(rows):
        return Counter(tuple(row[k] for k in fields) for row in rows)

    if len(scores) != 147 or roster(scores) != roster(companion):
        raise ValueError("supp7 requires the same models, test sets, corrections and outcomes as Figure 1b")

    external = {}
    for model, column, panel in (("Coxnet", "coxnet", "supp10"), ("BulkRNABERT", "bulkrnabert", "supp11"),
                                 ("BulkFormer", "bulkformer", "supp12")):
        for cohort in read_csv(DATA / f"{panel}_cohorts.csv"):
            for setting, suffix in (("2", "none"), ("3", "combat")):
                key = (model, cohort["cancer"], setting, cohort["cohort"])
                external[key] = (int(cohort["comparable_pairs"]), float(cohort[f"{column}_{suffix}"]))

    denominators = {}
    for row in scores:
        check_concordance(row, "supp7")
        test = (row["cancer"], row["test_set"])
        pairs = int(row["comparable_pairs"])
        if denominators.setdefault(test, pairs) != pairs:
            raise ValueError(f"supp7: comparable-pair counts differ across models or corrections in {test}")
        if row["setting"] != "1":
            key = (row["model"], row["cancer"].replace("\n", " "), row["setting"], row["test_set"])
            expected_pairs, expected_score = external[key]
            if pairs != expected_pairs or not math.isclose(float(row["cindex"]), expected_score, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"supp7: C-index differs from the matched external cohort score for {key}")


def verify_survival_values(panel, directory):
    def table(name, source=panel):
        return read_csv(directory / f"{source}_{name}.csv")

    if panel in ("4a", "supp9"):
        audit, bars, points = table("audit"), table("bars"), table("points")
        metric = "cindex" if panel == "supp9" else "auc"
        if any(float(p["x"]) != int(p["setting"]) for p in points):
            raise ValueError(f"{panel}: fold and cohort points must be centered on their bar")
        if metric == "cindex":
            for r in audit:
                check_concordance(r, panel)
        for bar in bars:
            matched = [r for r in audit if r["cancer"] == bar["cancer"] and r["setting"] == bar["setting"]
                       and r["status"] == "ok"]
            drawn = [r for r in points if r["cancer"] == bar["cancer"] and r["setting"] == bar["setting"]]
            if (int(bar["n_test_sets"]) != len(drawn)
                    or [(r["test_set"], r[metric]) for r in matched] != [(r["test_set"], r[metric]) for r in drawn]):
                raise ValueError(f"{panel}: points and eligible test sets differ")
            check_average([r[metric] for r in matched], bar[metric], panel)
    elif panel == "1b":
        verify_transfer_comparison(directory)
    elif panel == "supp7":
        verify_transfer_concordance(directory)
    elif panel == "2c":
        verify_tcga_comparison(directory)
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


def verify_tcga_comparison(directory):
    axes, = read_csv(directory / "2c_axes.csv")
    lower, upper = float(axes["minimum"]), float(axes["maximum"])
    if not lower == -upper < 0 or int(axes["head_epoch"]) != 10:
        raise ValueError("2c requires a symmetric delta axis and the epoch-10 head")

    pairs = read_csv(directory / "2c_pairs.csv")
    cancers = {row["cancer"] for row in pairs}
    if len(cancers) != 25 or len(pairs) != 25:
        raise ValueError("2c requires one displayed row for each of 25 cancers")
    by_fold = {}
    for row in read_csv(directory / "2c_folds.csv"):
        cancer, fold, model = row["cancer"], int(row["fold"]), row["source_model"]
        group = by_fold.setdefault((cancer, fold), {})
        if (cancer not in cancers or fold not in range(1, 6) or model not in TCGA_MODEL_COLUMNS or model in group
                or row["test_set"] != f"Fold {fold}" or row["setting"] != "1" or row["correction"] != "none"
                or row["endpoint"] != "PFS" or row["time_unit"] != "days"):
            raise ValueError(f"2c: invalid or duplicate evaluation for {cancer}, fold {fold}, {model}")
        group[model] = row
    if len(by_fold) != 125:
        raise ValueError("2c requires five outer test folds for each cancer")

    metadata = ("n_patients", "n_events", "status", "horizon", "cases", "controls")
    for key, group in by_fold.items():
        support = {tuple(row[k] for k in metadata) for row in group.values()}
        if set(group) != TCGA_MODEL_COLUMNS.keys() or len(support) != 1:
            raise ValueError(f"2c: mismatched model coverage, outcomes, or horizons for {key}")
        (n, events, status, horizon, cases, controls), = support
        if not 0 <= int(events) <= int(n) or int(n) < 1:
            raise ValueError(f"2c: inconsistent event count for {key}")
        if status == "ok":
            if (not math.isfinite(float(horizon)) or min(int(cases), int(controls)) < 5
                    or any(not 0 <= float(row["auc"]) <= 1 for row in group.values())):
                raise ValueError(f"2c: unsupported horizon or TD-AUC for {key}")
        elif status != "insufficient_support" or any(row["auc"] != "NA" for row in group.values()):
            raise ValueError(f"2c: unexpected ineligible fold values for {key}")

    for row in pairs:
        cancer = row["cancer"]
        groups = [by_fold[cancer, fold] for fold in range(1, 6)]
        reference = "m1000_step558000_bilinear"
        eligible = [g for g in groups if g[reference]["status"] == "ok"]
        expected_label = cancer if len(eligible) == 5 else f"{cancer} ({len(eligible)}/5)"
        if int(row["eligible_folds"]) != len(eligible) or row["label"] != expected_label:
            raise ValueError(f"2c: incorrect fold coverage for {cancer}")
        if cancer == "SKCM" and [sum(int(g[reference][k]) for g in groups) for k in ("n_patients", "n_events")] != [454, 322]:
            raise ValueError("2c requires the expanded SKCM cohort")
        for model, column in TCGA_MODEL_COLUMNS.items():
            check_average([g[model]["auc"] for g in eligible], row[column], f"2c/{cancer}/{model}")
            if not lower <= float(row["bilinear_auc"]) - float(row[column]) <= upper:
                raise ValueError(f"2c: delta for {cancer}/{model} exceeds the common axis")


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
    entries = {(item["panel"], item["file"]): item for item in manifest}
    if len(entries) != len(manifest):
        raise ValueError("Duplicate panel/file pair in the figure checksum manifest")
    declared_by_panel = {
        panel: (record["reference_pdf"], *filter(None, record["plot_inputs"].split(";")))
        for panel, record in index.items()
    }
    declared = {(panel, filename) for panel, files in declared_by_panel.items() for filename in files}
    if set(entries) != declared:
        raise ValueError("The figure index and checksum manifest disagree")
    if set(panels) == set(index):
        shipped = {
            path.relative_to(ROOT).as_posix()
            for path in (*REFERENCE.glob("*.pdf"), *DATA.iterdir())
            if path.is_file()
        }
        if shipped != {filename for _, filename in declared}:
            raise ValueError("The published files and figure index disagree")
    for panel in panels:
        script = index[panel]["script"]
        if script and not (ROOT / script).is_file():
            raise ValueError(f"{panel}: missing redraw script {script}")
        data_dir = DATA if index[panel]["status"] == "supplied_artwork" else directory
        for filename in declared_by_panel[panel]:
            item = entries[panel, filename]
            relative = Path(filename)
            path = data_dir / relative.name if relative.parts[0] == "plot_data" else ROOT / relative
            if path.stat().st_size != int(item["size_bytes"]) or digest(path) != item["sha256"]:
                raise ValueError(f"{panel}: checksum mismatch for {path}")
        verify_survival_values(panel, directory)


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
        if panel not in ("1c", "2b"):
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
    panels = args.panels or [panel for panel, row in index.items()
                            if args.action != "prepare" or row["status"] == "available"]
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
                reference = ROOT / index[panel]["reference_pdf"]
                if index[panel]["status"] == "supplied_artwork":
                    copied = digest(output / f"{panel}.pdf")
                    if copied != digest(reference):
                        raise ValueError(f"{panel}: supplied artwork copy differs from its source")
                    results[panel] = {"status": "supplied_artwork", "sha256": copied}
                    continue
                expected_pages = len(COHORT_PAGE_IDS.get(panel, (panel,)))
                metrics = compare_pdf(reference, output / f"{panel}.pdf", work, args.gs, expected_pages)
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
