#!/usr/bin/env python3
"""Redraw paper figures or rebuild their public plotting inputs from authorized study files."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from statistics import NormalDist, mean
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
TCGA_MODEL_COLUMNS = {
    "m1000_step558000_bilinear": "bilinear_auc",
    "raw_coxnet_fixed": "coxnet_auc",
    "bulkrnabert_mlp_cox": "bulkrnabert_auc",
    "m1000_step558000_mean": "mean_pooling_auc",
    "bulkformer_mean_cox": "bulkformer_auc",
}
PANEL_PAGE_COUNTS = {
    "supp1": 10,
    "supp1_new": 10,
    "supp4": 2,
}


ASSEMBLY_SCRIPT = "scripts/assemble_figures.py"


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
                raise ValueError(f"supp4 TD-AUC: missing reference fold for {key}")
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
    def table(name):
        return read_csv(directory / f"{panel}_{name}.csv")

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
    elif panel == "2e":
        verify_tcga_hr(directory)
    elif panel == "supp4":
        for metric in ("auc", "cindex"):
            verify_tcga_comparison(directory, metric)
    elif panel in ("4b", "4c", "4d", "supp10", "supp11", "supp12"):
        cohorts, rows = table("cohorts"), table("rows")
        if any("comparable_pairs" in row and int(row["comparable_pairs"]) <= 0 for row in cohorts):
            raise ValueError(f"{panel}: C-index requires comparable pairs for every cohort")
        model_columns = [c for c in rows[0] if c not in ("cancer", "label", "y", "is_mean")]
        for row in rows:
            matched = [c for c in cohorts if c["cancer"] == row["cancer"]]
            if row["is_mean"] == "FALSE":
                matched = [c for c in matched if c["label"] == row["label"]]
                if len(matched) != 1:
                    raise ValueError(f"{panel}: expected one held-out cohort for {row['label']}")
            for model in model_columns:
                check_average([c[model] for c in matched], row[model], panel)


def verify_tcga_hr(directory):
    """Reconcile the five fold-specific median splits with each pooled Cox estimate."""
    axes, = read_csv(directory / "2e_hr_axes.csv")
    limits = float(axes["minimum"]), float(axes["maximum"])
    if limits != (-2, 2) or float(axes["tick_limit"]) != 2 or int(axes["head_epoch"]) != 10:
        raise ValueError("2e requires a common ±2 HR difference axis and the epoch-10 head")
    reference = "m1000_step558000_bilinear"
    # S4's roster includes the seven folds without support for TD-AUC.
    roster = {(r["cancer"], int(r["fold"])): (int(r["n_patients"]), int(r["n_events"]))
              for r in read_csv(DATA / "2c_folds.csv") if r["source_model"] == reference}
    cancers = {c for c, _ in roster}
    if (len(cancers) != 25 or set(roster) != {(c, f) for c in cancers for f in range(1, 6)}
            or tuple(map(sum, zip(*roster.values()))) != (9661, 3968)):
        raise ValueError("2e requires all TCGA PFS patients and events")

    folds = {}
    for row in read_csv(directory / "2e_hr_folds.csv"):
        cancer, model, fold = row["cancer"], row["source_model"], int(row["fold"])
        key = cancer, model, fold
        if key in folds or (cancer, fold) not in roster or model not in TCGA_MODEL_COLUMNS:
            raise ValueError(f"2e: unexpected or duplicate fold {key}")
        n, events = roster[cancer, fold]
        low, high, tied = (int(row[k]) for k in ("n_low", "n_high", "n_at_median"))
        le, he = int(row["events_low"]), int(row["events_high"])
        # All patients at the fold median belong to the low-risk group.
        side_limit = (n - int(tied > 0)) // 2
        if ("hr" in row or "status" in row or not math.isfinite(float(row["risk_mean"]))
                or not 0 < float(row["sample_sd"]) < math.inf or not math.isfinite(float(row["median_risk"]))
                or (int(row["n_patients"]), int(row["n_events"])) != (n, events)
                or low + high != n or not 0 <= tied <= low or le + he != events
                or high > side_limit or low - tied > side_limit
                or not 0 <= le <= low or not 0 <= he <= high):
            raise ValueError(f"2e: inconsistent fold median split or counts for {key}")
        folds[key] = row
    if len(folds) != 625:
        raise ValueError("2e requires five held-out folds per cancer and model")

    estimates = read_csv(directory / "2e_hr_estimates.csv")
    by_key = {(r["cancer"], r["source_model"]): r for r in estimates}
    if len(estimates) != 125 or set(by_key) != {(c, m) for c in cancers for m in TCGA_MODEL_COLUMNS}:
        raise ValueError("2e requires one pooled HR per cancer and model")
    z = NormalDist().inv_cdf(.975)
    counts = ("n_patients", "n_events", "n_low", "n_high", "n_at_median", "events_low", "events_high")
    for (cancer, model), row in by_key.items():
        group = [folds[cancer, model, f] for f in range(1, 6)]
        if (row["method"] != "fold_median_pooled_cox" or "median_risk" in row
                or any(sum(int(f[col]) for f in group) != int(row[col]) for col in counts)):
            raise ValueError(f"2e: inconsistent median method or pooled counts for {cancer}/{model}")
        if (not 0 < int(row["informative_low"]) <= int(row["events_low"])
                or not 0 < int(row["informative_high"]) <= int(row["events_high"])):
            raise ValueError(f"2e: invalid pooled split or risk sets for {cancer}/{model}")
        hr, se, lower, upper, delta = (float(row[k]) for k in ("hr", "se_log_hr", "lower_95", "upper_95", "hr_difference"))
        if (not 0 < lower < hr < upper < math.inf or not 0 < se < math.inf
                or not math.isclose(math.log(hr / lower), z * se, abs_tol=1e-12)
                or not math.isclose(math.log(upper / hr), z * se, abs_tol=1e-12)):
            raise ValueError(f"2e: invalid HR or 95% interval for {cancer}/{model}")
        fdx = float(by_key[cancer, reference]["hr"])
        if not math.isclose(delta, fdx - hr, rel_tol=0, abs_tol=1e-12) or not limits[0] <= delta <= limits[1]:
            raise ValueError(f"2e: incorrect or clipped pooled HR difference for {cancer}/{model}")

    pairs = read_csv(directory / "2e_hr_pairs.csv")
    if len(pairs) != 25 or {r["cancer"] for r in pairs} != cancers:
        raise ValueError("2e requires paired HRs for all 25 cancers")
    for row in pairs:
        cancer = row["cancer"]
        if row["label"] != cancer or "eligible_folds" in row:
            raise ValueError(f"2e: unexpected fold eligibility label for {cancer}")
        for model, column in TCGA_MODEL_COLUMNS.items():
            score = float(row[column.removesuffix("_auc") + "_hr"])
            if score != float(by_key[cancer, model]["hr"]):
                raise ValueError(f"2e: displayed HR differs from the pooled fit for {cancer}/{model}")
    verify_continuous_scores(directory, reference, tuple(map(sum, zip(*roster.values()))))


def verify_continuous_scores(directory, reference, totals):
    """Reconstruct the paired tests and the Holm correction below the HR panel."""
    rows = read_csv(directory / "2e_continuous_scores.csv")
    if [r["comparator"] for r in rows] != [m for m in TCGA_MODEL_COLUMNS if m != reference]:
        raise ValueError("2e requires four continuous-score comparisons in panel order")
    probabilities = []
    for r in rows:
        if (r["reference"] != reference or r["strata"] != "cancer" or
                r["score"] != "standardized_by_cancer_fold" or
                (int(r["patients"]), int(r["events"])) != totals or
                (int(r["replicates"]), int(r["seed"])) != (10000, 20261221)):
            raise ValueError("2e requires standardized scores, cancer-only strata and 10,000 paired draws")
        delta = float(r["delta_loglik"])
        if (r["fdx_loglik"] != rows[0]["fdx_loglik"] or
                not math.isclose(delta, float(r["fdx_loglik"]) - float(r["comparator_loglik"]), abs_tol=1e-10)
                or not float(r["ci95_lo"]) < delta < float(r["ci95_hi"])):
            raise ValueError("2e: inconsistent continuous-score likelihood comparison")
        p = (int(r["exceedances"]) + 1) / (int(r["replicates"]) + 1)
        if not 0 < p <= 1 or not math.isclose(p, float(r["p_boot"]), abs_tol=1e-12):
            raise ValueError("2e: inconsistent paired bootstrap probability")
        probabilities.append(p)
    adjusted = 0.0
    for rank, i in enumerate(sorted(range(len(rows)), key=probabilities.__getitem__)):
        adjusted = min(1.0, max(adjusted, (len(rows) - rank) * probabilities[i]))
        if not math.isclose(adjusted, float(rows[i]["p_holm4"]), abs_tol=1e-12):
            raise ValueError("2e: incorrect Holm-adjusted P value")


def verify_tcga_comparison(directory, metric):
    panel = f"supp4 {metric}"
    is_auc = metric == "auc"
    table_id = "2c" if is_auc else "supp4"
    columns = {model: col.removesuffix("_auc") + "_" + metric for model, col in TCGA_MODEL_COLUMNS.items()}
    reference = "m1000_step558000_bilinear"
    axes, = read_csv(directory / f"{table_id}_axes.csv")
    lower, upper = float(axes["minimum"]), float(axes["maximum"])
    if not lower == -upper < 0 or int(axes["head_epoch"]) != 10:
        raise ValueError(f"{panel} requires a symmetric delta axis and the epoch-10 head")

    pairs = read_csv(directory / f"{table_id}_pairs.csv")
    cancers = {row["cancer"] for row in pairs}
    if len(cancers) != 25 or len(pairs) != 25:
        raise ValueError(f"{panel} requires one displayed row for each of 25 cancers")
    if not is_auc:
        companion = sorted(read_csv(directory / "2c_pairs.csv"), key=lambda row: (-float(row["bilinear_auc"]), row["cancer"]))
        if [row["cancer"] for row in pairs] != [row["cancer"] for row in companion]:
            raise ValueError(f"{panel} must use the cancer order from the TD-AUC page")
    by_fold = {}
    for row in read_csv(directory / f"{table_id}_folds.csv"):
        cancer, fold, model = row["cancer"], int(row["fold"]), row["source_model"]
        group = by_fold.setdefault((cancer, fold), {})
        if (cancer not in cancers or fold not in range(1, 6) or model not in TCGA_MODEL_COLUMNS or model in group
                or row["test_set"] != f"Fold {fold}" or row["setting"] != "1" or row["correction"] != "none"
                or row["endpoint"] != "PFS" or row["time_unit"] != "days"):
            raise ValueError(f"{panel}: invalid or duplicate evaluation for {cancer}, fold {fold}, {model}")
        group[model] = row
    if len(by_fold) != 125:
        raise ValueError(f"{panel} requires five outer test folds for each cancer")

    metadata = ("n_patients", "n_events", "status")
    metadata += ("horizon", "cases", "controls") if is_auc else ("comparable_pairs",)
    for key, group in by_fold.items():
        support = {tuple(row[k] for k in metadata) for row in group.values()}
        if set(group) != TCGA_MODEL_COLUMNS.keys() or len(support) != 1:
            raise ValueError(f"{panel}: mismatched model coverage or test-set metadata for {key}")
        (n, events, status, *details), = support
        if not 0 <= int(events) <= int(n) or int(n) < 1:
            raise ValueError(f"{panel}: inconsistent event count for {key}")
        if not is_auc:
            for fold in group.values():
                check_concordance(fold, panel)
            continue
        if status == "ok":
            horizon, cases, controls = details
            if (not math.isfinite(float(horizon)) or min(int(cases), int(controls)) < 5
                    or any(not 0 <= float(row["auc"]) <= 1 for row in group.values())):
                raise ValueError(f"{panel}: unsupported horizon or TD-AUC for {key}")
        elif status != "insufficient_support" or any(row["auc"] != "NA" for row in group.values()):
            raise ValueError(f"{panel}: unexpected ineligible fold values for {key}")

    if sum(g[reference]["status"] == "ok" for g in by_fold.values()) != (118 if is_auc else 125):
        raise ValueError(f"{panel}: unexpected number of eligible test folds")
    for row in pairs:
        cancer = row["cancer"]
        groups = [by_fold[cancer, fold] for fold in range(1, 6)]
        eligible = [g for g in groups if g[reference]["status"] == "ok"]
        expected_label = cancer if len(eligible) == 5 else f"{cancer} ({len(eligible)}/5)"
        if int(row["eligible_folds"]) != len(eligible) or row["label"] != expected_label:
            raise ValueError(f"{panel}: incorrect fold coverage for {cancer}")
        if cancer == "SKCM" and [sum(int(g[reference][k]) for g in groups) for k in ("n_patients", "n_events")] != [454, 322]:
            raise ValueError(f"{panel} requires the expanded SKCM cohort")
        for model, column in columns.items():
            check_average([g[model][metric] for g in eligible], row[column], f"{panel}/{cancer}/{model}")
            if not lower <= float(row[columns[reference]]) - float(row[column]) <= upper:
                raise ValueError(f"{panel}: delta for {cancer}/{model} exceeds the common axis")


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
        if panel not in ("2a", "2d"):
            cmd += ["--output", str(output / f"{panel}.pdf" if action == "redraw" else work / f"{panel}.pdf")]
    env = dict(os.environ, M1000_FIGURE_PYTHON=sys.executable, M1000_FIGURE_MODE=action,
               M1000_FIGURE_DATA=str(output if action == "prepare" else DATA),
               M1000_FIGURE_OUTPUT=str(output), M1000_TCGA100_FIGURE_OUTPUT=str(output),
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
    parser.add_argument("panels", nargs="*", help="Panel IDs, default all available panels")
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
                expected_pages = PANEL_PAGE_COUNTS.get(panel, 1)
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
