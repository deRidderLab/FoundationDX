#!/usr/bin/env python3
"""Build reproducible cohort views without moving or changing fitted artifacts.

The input fit inventory contains M1000-relative canonical paths.  During a
migration, source_root supplies staged report/config files, output_root receives
the view tree, and staged_assets maps canonical path prefixes to their existing
locations.  Symlinks are always calculated for the eventual run_root location.
The same API works for a fresh run with all three roots equal.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile


TASKS = {"tcga", "melanoma", "soft_tissue_sarcoma", "breast", "colon"}
CORRECTIONS = {"none", "combat_train_only", "combat_transductive"}
ROUTES = {"direct", "pseudo_tpm", "native_source_coordinate"}
STATES = {"epoch0", "step558000"}
CELL_FIELDS = ("task", "cohort", "model", "route", "correction")
PROVENANCE_FIELDS = (
    "source_run", "source_code_identity", "source_job_id", "source_job_identity",
    "source_completion_sha256", "input_correction", "head_sha256",
)
INDEX_FIELDS = [
    "task", "branch", "cohort", "endpoint", "time_unit", "model", "family",
    "state", "head", "route", "correction", "fold", "job_id", "heldout_group",
    "training_dataset", "fit_directory", "job_directory", "prediction_file",
    "browse_link", "shared_fit_cohorts", "evaluated_cohorts_for_route",
    "cohort_prediction_n", "cohort_events", "training_n", "training_events",
    "test_n", "new_fit", "artifact_kind", *PROVENANCE_FIELDS,
]
HISTORICAL = {
    "historical_glmnet_cox_alpha001": (
        "historical_raw_expression", "penalized_cox", "glmnet_cox_results"),
    "historical_glmnet_cox_bic_alpha05": (
        "historical_log2_expression", "penalized_cox_bic", "glmnet_cox_results_en_BIC"),
}
_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class BrowseError(ValueError):
    """The supplied result inventory or presentation tree is inconsistent."""


def _check(condition, message):
    if not condition:
        raise BrowseError(message)


def _component(value, label):
    _check(isinstance(value, str) and bool(_COMPONENT.fullmatch(value)) and value not in {".", ".."},
           f"Unsafe {label}: {value!r}")
    return value


def _inside(path, root, label):
    try:
        path.relative_to(root)
    except ValueError as error:
        raise BrowseError(f"{label} escapes the package: {path}") from error
    return path


def _integer(value, label, minimum=0):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise BrowseError(f"Invalid {label}: {value!r}") from error
    _check(math.isfinite(number) and number == int(number) and number >= minimum,
           f"Invalid {label}: {value!r}")
    return int(number)


def _number(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise BrowseError(f"Invalid {label}: {value!r}") from error
    _check(math.isfinite(number), f"Nonfinite {label}: {value!r}")
    return number


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path):
    with path.open() as stream:
        return json.load(stream)


def _csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        _check(fields and len(set(fields)) == len(fields), f"Missing or duplicate CSV columns: {path}")
        rows = list(reader)
    _check(all(None not in row and all(value is not None for value in row.values()) for row in rows),
           f"Malformed CSV row: {path}")
    return fields, rows


def _required(fields, needed, label):
    _check(set(needed) <= set(fields), f"Missing columns in {label}: {sorted(set(needed) - set(fields))}")


def _model(job, head):
    if job["family"] == "m1000":
        return f"m1000_{job['state']}_{head}"
    if job["family"] == "penalized_cox":
        return "raw_glmnet_cox_bic_alpha05" if head == "cox_bic" else "raw_glmnet_cox_alpha001"
    return {"bulkrnabert": "bulkrnabert_mlp_cox", "bulkformer": "bulkformer_mean_cox"}[job["family"]]


def _method(job):
    if job["family"] == "m1000":
        return "m1000_epoch0" if job["state"] == "epoch0" else "m1000_best_step558000"
    return "raw_glmnet" if job["family"] == "penalized_cox" else job["family"]


def _cohorts(job):
    if job["branch"] == "tcga":
        return ["TCGA_" + job["cancer"]]
    return job["heldout_datasets"] if job["branch"] == "lodo" else job["external_datasets"]


def _job_validate(job):
    for field in ("task", "branch", "family", "state", "route", "correction", "job_id", "heads"):
        _check(field in job, f"Job lacks {field}")
    _component(job["job_id"], "job ID")
    _check(job["task"] in TASKS, f"Unexpected task: {job['task']}")
    expected_branch = "tcga" if job["task"] == "tcga" else (
        "lodo" if job["task"] in {"melanoma", "soft_tissue_sarcoma"} else "external")
    _check(job["branch"] == expected_branch, f"Wrong branch for {job['job_id']}")
    _check(job["correction"] in CORRECTIONS, f"Unexpected correction in {job['job_id']}")
    _check(job["route"] in ROUTES, f"Unexpected route in {job['job_id']}")
    heads = job["heads"]
    _check(isinstance(heads, list) and heads and len(set(heads)) == len(heads), "Invalid job heads")
    if job["family"] == "m1000":
        _check(job["state"] in STATES and set(heads) <= {"bilinear", "mean", "max"}
               and job["route"] in {"direct", "pseudo_tpm"}, "Invalid M1000 method")
    else:
        _check(job["family"] in {"penalized_cox", "bulkrnabert", "bulkformer"}, "Unexpected model family")
        _check(job["route"] == "native_source_coordinate", "Baseline route changed")
        _check(set(heads) == ({"cox", "cox_bic"} if job["family"] == "penalized_cox" else {"cox"}),
               "Baseline heads differ from the accepted design")
        _check(job["state"] == ("raw" if job["family"] == "penalized_cox" else "pretrained"),
               "Unexpected baseline state")
    if job["branch"] != "lodo":
        _check(job["correction"] == "none", "External/TCGA correction must be none")
        if job["family"] == "m1000":
            _check(job["route"] == "direct", "External/TCGA fitting route must be direct")
    if job["branch"] == "tcga":
        _component(job.get("cancer"), "TCGA cancer")
        _check(job["family"] != "penalized_cox", "Historical TCGA Cox must not masquerade as a new fit")
    elif job["branch"] == "lodo":
        _component(job.get("heldout_group"), "held-out group")
        train, test = job.get("train_ids"), job.get("test_ids")
        _check(isinstance(train, list) and isinstance(test, list) and train and test,
               "LODO job lacks its locked sample partition")
        _check(len(set(train)) == len(train) and len(set(test)) == len(test) and not set(train) & set(test),
               "LODO sample partition has duplicates or overlap")
    else:
        _component(job.get("training_dataset"), "training dataset")
    cohorts = _cohorts(job)
    _check(isinstance(cohorts, list) and cohorts and len(set(cohorts)) == len(cohorts), "Invalid cohort list")
    for cohort in cohorts:
        _component(cohort, "cohort")


class _Assets:
    def __init__(self, package, run, source, mappings):
        self.package, self.run, self.source = package, run, source
        self.mappings = {}
        for key, value in (mappings or {}).items():
            prefix = Path(key)
            if not prefix.is_absolute():
                prefix = package / prefix
            prefix = Path(os.path.abspath(prefix))
            _inside(prefix, package, "Staged canonical prefix")
            actual = Path(value).resolve(strict=True)
            _inside(actual, package, "Staged asset")
            _check(prefix not in self.mappings, f"Duplicate staged canonical prefix: {prefix}")
            self.mappings[prefix] = actual

    def get(self, canonical):
        _inside(canonical, self.package, "Canonical asset")
        for prefix in (canonical, *canonical.parents):
            if prefix in self.mappings:
                actual = self.mappings[prefix]
                return self._exists(actual / canonical.relative_to(prefix))
        if canonical == self.run or self.run in canonical.parents:
            staged = self.source / canonical.relative_to(self.run)
            if staged.exists():
                return self._exists(staged)
        return self._exists(canonical)

    def optional(self, canonical):
        try:
            return self.get(canonical)
        except FileNotFoundError:
            return None

    def _exists(self, path):
        return _inside(path.resolve(strict=True), self.package, "Resolved asset")


def _atomic_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".browse-", delete=False) as raw:
            temporary = Path(raw.name)
            compressed = gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) if path.suffix == ".gz" else raw
            stream = io.TextIOWrapper(compressed, encoding="utf-8", newline="", write_through=True)
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            if compressed is not raw:
                stream.close()
            else:
                stream.detach()
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _check_parents(path, root):
    _inside(path, root, "Presentation path")
    for parent in [path, *path.parents]:
        if parent == root:
            break
        _check(not parent.is_symlink(), f"Presentation directories must not be symlinks: {parent}")
        _check(not parent.exists() or parent.is_dir(), f"Presentation parent is not a directory: {parent}")


def _validate_tree(root, views, links, tasks, *, require_complete):
    for task in tasks:
        directory = root / task / "outputs" / ("by_cancer" if task == "tcga" else "by_cohort")
        expected = {Path(view).name for view in views if Path(view).parts[0] == task}
        if directory.exists():
            _check(not directory.is_symlink(), f"Browser root cannot be a symlink: {directory}")
            present = {p.name for p in directory.iterdir()}
            _check(present <= expected, f"Unexpected cohort directories in {directory}: {sorted(present - expected)}")
            if require_complete:
                _check(present == expected, f"Missing cohort directories in {directory}")
        elif require_complete:
            raise BrowseError(f"Missing browser directory: {directory}")
    for relative in views:
        folder = root / relative
        _check_parents(folder, root)
        expected_files = {"metrics.csv", "predictions.csv.gz", "fit_index.csv"}
        expected_links = {str(Path(link).relative_to(relative)) for link in links if Path(relative) in Path(link).parents}
        expected_directories = {str(parent) for link in expected_links for parent in Path(link).parents
                                if str(parent) != "."}
        if not folder.exists():
            _check(not require_complete, f"Missing cohort view: {folder}")
            continue
        actual_files = set()
        for current, directories, filenames in os.walk(folder, followlinks=False):
            for name in directories[:]:
                path = Path(current) / name
                if path.is_symlink():
                    actual_files.add(str(path.relative_to(folder)))
                    directories.remove(name)
                else:
                    _check(str(path.relative_to(folder)) in expected_directories,
                           f"Unexpected browser directory: {path}")
            for name in filenames:
                actual_files.add(str((Path(current) / name).relative_to(folder)))
        allowed = expected_files | expected_links
        _check(actual_files <= allowed, f"Unexpected files/links in {folder}: {sorted(actual_files - allowed)}")
        if require_complete:
            _check(actual_files == allowed, f"Missing files/links in {folder}: {sorted(allowed - actual_files)}")


def build_browse_views(run_root, *, source_root=None, output_root=None, package_root=None,
                       jobs_path=None, staged_assets=None, validate_only=False):
    """Create or verify views from the accepted, already rebased collection.

    staged_assets is a mapping of canonical M1000-relative prefixes (or absolute
    canonical paths) to existing source directories/files inside M1000.  Its
    longest matching prefix wins.  The returned manifest is for the caller to
    persist in its own presentation/migration receipt; no fitted artifact is
    modified.  validate_only checks existing view contents and links, writing
    nothing.
    """
    run = Path(run_root).absolute()
    if package_root is None:
        candidates = [p for p in [run, *run.parents] if p.name == "M1000"]
        _check(bool(candidates), "Supply package_root when run_root has no M1000 ancestor")
        package_root = candidates[0]
    package = Path(package_root).resolve(strict=True)
    run = _inside(Path(os.path.abspath(run)), package, "Run root")
    _inside(run.resolve(strict=False), package, "Resolved run root")
    source = _inside(Path(source_root or run).resolve(strict=True), package, "Source root")
    output = _inside(Path(os.path.abspath(output_root or run)), package, "Output root")
    _inside(output.resolve(strict=False), package, "Resolved output root")
    _check(not output.is_symlink(), "Output root must not be a symlink")
    assets = _Assets(package, run, source, staged_assets)
    if jobs_path is None:
        candidates = [source / "workflow/config/jobs.json", source / "config/jobs.json"]
        jobs_path = next((p for p in candidates if p.is_file()), None)
        _check(jobs_path is not None, "Missing workflow/config/jobs.json or config/jobs.json")
    jobs_path = _inside(Path(jobs_path).resolve(strict=True), package, "Jobs source")
    jobs = _json(jobs_path)
    _check(isinstance(jobs, list) and jobs, "Empty or invalid job schedule")
    for job in jobs:
        _job_validate(job)
    job_map = {j["job_id"]: j for j in jobs}
    _check(len(job_map) == len(jobs), "Duplicate job ID")
    cohort_group, group_partition = {}, {}
    for job in jobs:
        if job["branch"] == "lodo":
            group = (job["task"], job["heldout_group"])
            partition = (frozenset(job["heldout_datasets"]), frozenset(job["train_ids"]), frozenset(job["test_ids"]))
            _check(group not in group_partition or group_partition[group] == partition, "Protected group partition changed between jobs")
            group_partition[group] = partition
            for cohort in job["heldout_datasets"]:
                key = (job["task"], cohort)
                _check(key not in cohort_group or cohort_group[key] == group, "Cohort assigned to multiple held-out groups")
                cohort_group[key] = group
    report_paths = {name: _inside((source / "reports" / name).resolve(strict=True), package, "Report source")
                    for name in ("fit_coverage.csv", "metrics.csv", "predictions.csv.gz")}
    fit_fields, coverage = _csv(report_paths["fit_coverage.csv"])
    metric_fields, metrics = _csv(report_paths["metrics.csv"])
    prediction_fields, predictions = _csv(report_paths["predictions.csv.gz"])
    _required(fit_fields, ["job_id", "head", "fold", "fit_directory", "training_n", "training_events", "test_n", *PROVENANCE_FIELDS], "fit coverage")
    _required(metric_fields, [*CELL_FIELDS, "branch", "family", "state", "head", "endpoint", "time_unit", "n_patients", "n_events"], "metrics")
    _required(prediction_fields, [*CELL_FIELDS, "branch", "family", "state", "head", "sample_id", "patient_id", "time", "event", "risk", "fold", "endpoint", "time_unit", *PROVENANCE_FIELDS], "predictions")
    expected_fit_keys = {(j["job_id"], head, fold) for j in jobs for head in j["heads"]
                         for fold in (range(1, 6) if j["branch"] == "tcga" else [0])}
    fits, metadata, score_metadata, complete_hashes = {}, {}, {}, {}
    for row in coverage:
        key = (row["job_id"], row["head"], _integer(row["fold"], "fit fold"))
        _check(key in expected_fit_keys and key not in fits, f"Unexpected or duplicate fit key: {key}")
        job, head, fold = job_map[key[0]], key[1], key[2]
        job_dir = run / job["task"] / "outputs" / job["job_id"]
        fit_dir = job_dir / "fits"
        if fold:
            fit_dir /= f"fold_{fold}"
        fit_dir /= head
        _check(row["fit_directory"] == str(fit_dir.relative_to(package)), f"Noncanonical fit_directory for {key}")
        for field in ("task", "branch", "family", "state"):
            _check(row.get(field) == job[field], f"Coverage {field} differs from job: {key}")
        _check(row["source_job_id"] == job["job_id"] and row.get("new_fit", "True").lower() == "true", "Invalid accepted fit provenance")
        if job["job_id"] not in complete_hashes:
            complete_hashes[job["job_id"]] = _sha256(assets.get(job_dir / "complete.json"))
        _check(row["source_completion_sha256"] == complete_hashes[job["job_id"]], f"Accepted job completion hash mismatch: {key}")
        meta = _json(assets.get(fit_dir / "fit_meta.json"))
        _check(meta.get("job") == job and meta.get("head") == head and meta.get("fold") == fold,
               f"Fit metadata identity differs: {key}")
        _check(meta.get("head_sha256") == row["head_sha256"], f"Saved head identity differs: {key}")
        train, test = meta.get("train_ids"), meta.get("test_ids")
        _check(isinstance(train, list) and isinstance(test, list) and train and test
               and len(set(train)) == len(train) and len(set(test)) == len(test) and not set(train) & set(test),
               f"Invalid fit sample partition: {key}")
        _check(len(train) == _integer(row["training_n"], "training_n") == meta.get("n_training")
               and len(test) == _integer(row["test_n"], "test_n")
               and _integer(row["training_events"], "training_events") == meta.get("training_events"),
               f"Fit sample/event count mismatch: {key}")
        if job["branch"] == "lodo":
            _check(set(train) == set(job["train_ids"]) and set(test) == set(job["test_ids"]), "Fit differs from protected outer partition")
        _check(meta.get("test_outcomes_used_for_fitting") is False and meta.get("prediction_replay") is True,
               f"Fit acceptance flags failed: {key}")
        assets.get(fit_dir / "predictions.csv")
        fits[key], metadata[key] = row, meta
        if job["branch"] == "external" and job["family"] == "m1000":
            score_dir = job_dir / "scores/pseudo_tpm" / head
            score_path = assets.optional(score_dir / "score_meta.json")
            if score_path is not None:
                score = _json(score_path)
                ids = score.get("test_ids")
                _check(score.get("head_sha256") == row["head_sha256"] and score.get("new_fit_performed") is False
                       and score.get("target_outcomes_used") is False and isinstance(ids, list) and ids
                       and len(set(ids)) == len(ids) and set(ids) <= set(test), "Invalid frozen-head pseudo-TPM score metadata")
                assets.get(score_dir / "predictions.csv")
                score_metadata[key] = score
    _check(set(fits) == expected_fit_keys, "Missing accepted fitted heads")

    cells, cell_folds, patient_keys, truth, tcga_folds, observed_ids = {}, {}, set(), {}, {}, {}
    route_cohorts_by_fit = {}
    tcga_cohorts = {"TCGA_" + job["cancer"] for job in jobs if job["branch"] == "tcga"}
    historical_rows = {}
    for row in predictions:
        cell = tuple(row[field] for field in CELL_FIELDS)
        task, cohort, model, route, correction = cell
        _check(task in TASKS and correction in CORRECTIONS, f"Unexpected prediction domain: {cell}")
        _component(cohort, "prediction cohort")
        sample, patient = row["sample_id"], row["patient_id"]
        _check(bool(sample) and bool(patient), "Missing sample/patient ID")
        unique = (*cell, sample)
        _check(unique not in patient_keys, f"Duplicate final prediction key: {unique}")
        patient_keys.add(unique)
        event, time, fold = _integer(row["event"], "event"), _number(row["time"], "time"), _integer(row["fold"], "prediction fold")
        _check(event in {0, 1} and time >= 0, "Invalid survival outcome")
        _number(row["risk"], "risk")
        truth_key = (task, cohort, sample)
        outcome = (patient, time, event, row["endpoint"], row["time_unit"])
        _check(truth_key not in truth or truth[truth_key] == outcome, "Canonical outcome changed between models/routes")
        truth[truth_key] = outcome
        if task == "tcga":
            _check(1 <= fold <= 5, "TCGA prediction fold must be 1..5")
            fold_key = (cohort, patient)
            _check(fold_key not in tcga_folds or tcga_folds[fold_key] == fold, "TCGA held-out fold changed between methods")
            tcga_folds[fold_key] = fold
        else:
            _check(fold == 0, "LODO/external prediction fold must be zero")
        if model in HISTORICAL:
            _check(task == "tcga" and cohort in tcga_cohorts
                   and route == HISTORICAL[model][0] and correction == "none" and row["branch"] == "tcga"
                   and row["family"] == "penalized_cox" and row["state"] == "historical"
                   and row["head"] == "elastic_net_cox", "Unexpected historical result domain")
            historical_rows.setdefault((cohort, model), []).append(row)
        else:
            key = (row["source_job_id"], row["head"], fold)
            _check(key in fits, f"Prediction does not identify an accepted fit: {key}")
            job = job_map[key[0]]
            _check(task == job["task"] and cohort in _cohorts(job) and model == _model(job, key[1])
                   and correction == job["correction"], f"Unexpected cohort/model filter: {cell}")
            for field in ("branch", "family", "state"):
                _check(row[field] == job[field], f"Prediction {field} differs from job")
            for field in PROVENANCE_FIELDS:
                _check(row[field] == fits[key][field], f"Prediction provenance differs for {key}/{field}")
            _check(route == job["route"] or (route == "pseudo_tpm" and key in score_metadata),
                   "Pseudo-TPM view lacks a saved scoring artifact, or route changed")
            observed_ids.setdefault((*key, route), set()).add(sample)
            route_cohorts_by_fit.setdefault((key[0], key[1], route), set()).add(cohort)
        cells.setdefault(cell, []).append(row)
        cell_folds.setdefault((cell, fold), []).append(row)
    _check(bool(cells), "Empty prediction collection")
    expected_cells = {(j["task"], cohort, _model(j, head), j["route"], j["correction"])
                      for j in jobs for cohort in _cohorts(j) for head in j["heads"]}
    for key, meta in metadata.items():
        job = job_map[key[0]]
        _check(observed_ids.get((*key, job["route"])) == set(meta["test_ids"]), f"Collected held-out sample set differs: {key}")
        if key in score_metadata:
            score_ids = set(score_metadata[key]["test_ids"])
            _check(observed_ids.get((*key, "pseudo_tpm")) == score_ids,
                   f"Collected pseudo-TPM population differs: {key}")
            cohorts = {cohort for task, cohort, sample in truth if task == job["task"] and sample in score_ids}
            for cohort in cohorts:
                expected_cells.add((job["task"], cohort, _model(job, key[1]), "pseudo_tpm", job["correction"]))
    for job in jobs:
        if job["branch"] == "tcga":
            for model, (route, _, _) in HISTORICAL.items():
                expected_cells.add(("tcga", "TCGA_" + job["cancer"], model, route, "none"))
    _check(set(cells) == expected_cells, f"Prediction cell coverage differs; missing={sorted(expected_cells - set(cells))}, unexpected={sorted(set(cells) - expected_cells)}")

    historical_paths = {}
    for (cohort, model), rows in historical_rows.items():
        _, baseline, result_dir = HISTORICAL[model]
        canonical = package / "survival_complete/tcga/baselines" / baseline / "historical" / result_dir / (cohort[5:] + "_glmnet_cox_predictions.csv")
        actual = assets.get(canonical)
        digest = _sha256(actual)
        fields, original = _csv(actual)
        _required(fields, ["patient_id", "fold", "time", "event", "risk"], "historical predictions")
        archived = {x["patient_id"]: x for x in original}
        _check(len(archived) == len(original) and set(archived) == {x["patient_id"] for x in rows}, "Historical patient coverage differs")
        for row in rows:
            old = archived[row["patient_id"]]
            canonical_time, old_time = float(row["time"]), float(old["time"])
            _check(row["source_completion_sha256"] == digest and int(row["fold"]) == _integer(old["fold"], "historical fold")
                   and int(row["event"]) == _integer(old["event"], "historical event")
                   and (canonical_time == old_time or canonical_time == 0 and old_time == .01)
                   and math.isclose(float(row["risk"]), _number(old["risk"], "historical risk"), rel_tol=1e-12, abs_tol=1e-14),
                   "Historical fold/outcome/risk or file hash differs; risk signs must remain unchanged")
        historical_paths[(cohort, model)] = canonical

    metric_map = {}
    for row in metrics:
        cell = tuple(row[field] for field in CELL_FIELDS)
        _check(cell in cells and cell not in metric_map, f"Unexpected or duplicate metric key: {cell}")
        selected = cells[cell]
        _check(_integer(row["n_patients"], "metric patient count") == len(selected)
               and _integer(row["n_events"], "metric event count") == sum(int(x["event"]) for x in selected),
               f"Metric population count differs: {cell}")
        for field in ("branch", "family", "state", "head", "endpoint", "time_unit"):
            _check({x[field] for x in selected} == {row[field]}, f"Metric/prediction domain differs: {cell}/{field}")
        _check(len({x["patient_id"] for x in selected}) == len(selected), f"Duplicate patient within a metric cell: {cell}")
        metric_map[cell] = row
    _check(set(metric_map) == expected_cells, "Missing metric cells")
    expected_path = source / "reports/expected_counts.json"
    if expected_path.is_file():
        expected_path = _inside(expected_path.resolve(strict=True), package, "Expected-counts source")
        expected = _json(expected_path)
        for field, count in (("array_units", len(jobs)), ("new_final_heads", len(fits)), ("expected_final_metric_cells", len(metrics))):
            _check(expected.get(field) == count, f"Release count differs for {field}")

    views, links = {}, {}
    for cell, rows in cells.items():
        task, cohort, model, route, correction = cell
        slug = cohort[5:] if task == "tcga" else cohort
        relative = str(Path(task) / "outputs" / ("by_cancer" if task == "tcga" else "by_cohort") / slug)
        view = views.setdefault(relative, {"task": task, "cohort": cohort, "metrics": [], "predictions": [], "fits": []})
        view["metrics"].append(metric_map[cell])
        view["predictions"].extend(rows)
        for fold in sorted({int(row["fold"]) for row in rows}):
            subset = cell_folds[(cell, fold)]
            first = subset[0]
            index = {name: "" for name in INDEX_FIELDS}
            for field in [*CELL_FIELDS, "branch", "family", "state", "head", "endpoint", "time_unit", *PROVENANCE_FIELDS]:
                index[field] = first[field]
            index.update(fold=str(fold), cohort_prediction_n=str(len(subset)),
                         cohort_events=str(sum(int(row["event"]) for row in subset)))
            if model in HISTORICAL:
                target = historical_paths[(cohort, model)]
                link_name = model + ".csv"
                index.update(job_id=first["source_job_id"], prediction_file=str(target.relative_to(package)),
                             new_fit="False", artifact_kind="historical_saved_predictions",
                             shared_fit_cohorts=json.dumps([cohort]), evaluated_cohorts_for_route=json.dumps([cohort]),
                             test_n=str(len(subset)))
            else:
                key = (first["source_job_id"], first["head"], fold)
                fit, job = fits[key], job_map[key[0]]
                job_directory = run / task / "outputs" / job["job_id"]
                target = job_directory
                link_name = _method(job) if task == "tcga" else str(Path("models") / correction / route / _method(job))
                prediction_file = package / fit["fit_directory"] / "predictions.csv"
                if job["branch"] == "external" and route == "pseudo_tpm":
                    target = job_directory / "scores/pseudo_tpm"
                    prediction_file = target / key[1] / "predictions.csv"
                route_cohorts = sorted(route_cohorts_by_fit[(key[0], key[1], route)])
                index.update({field: fit[field] for field in ("fit_directory", "training_n", "training_events", "test_n", *PROVENANCE_FIELDS)})
                index.update(job_id=job["job_id"], heldout_group=job.get("heldout_group", ""),
                             training_dataset=job.get("training_dataset", ""), job_directory=str(job_directory.relative_to(package)),
                             prediction_file=str(prediction_file.relative_to(package)), new_fit="True", artifact_kind="saved_fit",
                             shared_fit_cohorts=json.dumps(sorted(_cohorts(job))), evaluated_cohorts_for_route=json.dumps(route_cohorts))
            index["browse_link"] = link_name
            view["fits"].append(index)
            link_relative = str(Path(relative) / link_name)
            _check(link_relative not in links or links[link_relative] == target, "Conflicting method alias targets")
            links[link_relative] = target
    tasks = {j["task"] for j in jobs}
    _validate_tree(output, views, links, tasks, require_complete=validate_only)
    link_texts = {}
    for relative, target in links.items():
        _inside(target, package, "Link target")
        assets.get(target)
        text = os.path.relpath(target, (run / relative).parent)
        _check(not Path(text).is_absolute() and Path(os.path.abspath((run / relative).parent / text)) == target,
               "Invalid relative browser link")
        link_texts[relative] = text
        destination = output / relative
        _check_parents(destination.parent, output)
        if destination.is_symlink():
            _check(str(destination.readlink()) == text, f"Existing browser link has a different target: {destination}")
        else:
            _check(not destination.exists(), f"Browser link would replace a physical artifact: {destination}")
            _check(not validate_only, f"Missing browser link: {destination}")
    manifest_views = []
    for relative, view in sorted(views.items()):
        view["metrics"].sort(key=lambda row: tuple(row[field] for field in CELL_FIELDS))
        view["predictions"].sort(key=lambda row: (*[row[field] for field in CELL_FIELDS], int(row["fold"]), row["sample_id"]))
        view["fits"].sort(key=lambda row: (row["model"], row["route"], row["correction"], int(row["fold"])))
        tables = [("metrics.csv", metric_fields, view["metrics"]),
                  ("predictions.csv.gz", prediction_fields, view["predictions"]),
                  ("fit_index.csv", INDEX_FIELDS, view["fits"])]
        for name, fields, rows in tables:
            path = output / relative / name
            _check(not path.is_symlink(), f"Generated table must not be a symlink: {path}")
            if validate_only:
                actual_fields, actual_rows = _csv(path)
                _check(actual_fields == fields and actual_rows == rows, f"Browser table differs from accepted collection: {path}")
            else:
                _atomic_csv(path, fields, rows)
        manifest_views.append({"path": relative, "task": view["task"], "cohort": view["cohort"],
                               "metric_rows": len(view["metrics"]), "prediction_rows": len(view["predictions"]),
                               "fit_index_rows": len(view["fits"])})
    if not validate_only:
        for relative, text in sorted(link_texts.items()):
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.is_symlink():
                destination.symlink_to(text)
    _validate_tree(output, views, links, tasks, require_complete=True)
    inputs = [jobs_path, *report_paths.values()]
    if expected_path.is_file():
        inputs.append(expected_path)
    return {"schema_version": 1, "status": "verified" if validate_only else "built",
            "run_root": str(run), "package_root": str(package), "output_root": str(output),
            "source_root": str(source), "source_files": [{"path": str(path), "bytes": path.stat().st_size,
                "sha256": _sha256(path)} for path in inputs], "relative_links_only": True,
            "targets_checked_with_staging_map": bool(staged_assets), "jobs": len(jobs),
            "accepted_fitted_heads": len(fits), "metric_rows": len(metrics), "prediction_rows": len(predictions),
            "fit_index_rows": sum(len(view["fits"]) for view in views.values()),
            "view_count": len(views), "link_count": len(links), "views": manifest_views,
            "links": [{"path": relative, "target": link_texts[relative],
                       "canonical_target": str(links[relative].relative_to(package))} for relative in sorted(links)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--package-root", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--jobs-path", type=Path)
    parser.add_argument("--staged-assets", type=Path, help="JSON mapping canonical path prefixes to existing staged/source assets")
    parser.add_argument("--verify", action="store_true", help="Verify existing generated views without writing")
    args = parser.parse_args(argv)
    result = build_browse_views(args.run_root, package_root=args.package_root, source_root=args.source_root,
        output_root=args.output_root, jobs_path=args.jobs_path,
        staged_assets=_json(args.staged_assets) if args.staged_assets else None, validate_only=args.verify)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
