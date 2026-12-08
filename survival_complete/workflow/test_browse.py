#!/usr/bin/env python3
"""Small saved-artifact fixtures for the presentation-only browser."""
import copy
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("survival_browse", Path(__file__).with_name("browse.py"))
browse = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(browse)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Fixture:
    def __init__(self, directory, nested=False):
        self.package = Path(directory) / "M1000"
        self.canonical = self.package / "survival_complete"
        self.root = self.canonical / "runs/fresh_fixture" if nested else self.canonical
        self.root.mkdir(parents=True)
        self.jobs, self.coverage, self.predictions = [], [], []
        self.add("melanoma", "m1000", "epoch0", ["liu_2019_pd1", "vanallen_2015_ctla4"], group="phs000452_liu_vanallen")
        self.add("melanoma", "penalized_cox", "raw", ["liu_2019_pd1", "vanallen_2015_ctla4"], group="phs000452_liu_vanallen")
        self.add("soft_tissue_sarcoma", "m1000", "step558000", ["GSE40018", "GSE40021"],
                 group="GSE40025", route="pseudo_tpm", correction="combat_train_only")
        self.add("breast", "m1000", "epoch0", ["METABRIC", "SCANB_GSE96058"], pseudo=["METABRIC"])
        self.add("breast", "penalized_cox", "raw", ["METABRIC", "SCANB_GSE96058"])
        self.add("colon", "m1000", "step558000", ["GSE14333", "GSE33113", "GSE39582", "SILU"],
                 pseudo=["GSE14333", "GSE33113", "GSE39582"])
        for family, state in [("m1000", "epoch0"), ("m1000", "step558000"),
                              ("bulkrnabert", "pretrained"), ("bulkformer", "pretrained")]:
            self.add("tcga", family, state, ["TCGA_BRCA"])
        self.historical()
        self.write_reports()

    def population(self, task, cohorts):
        rows = []
        for cohort in cohorts:
            for index in range(10 if task == "tcga" else 2):
                sample = f"{cohort}__sample_{index}"
                rows.append({"sample_id": sample, "patient_id": f"{cohort}:patient_{index}",
                             "cohort": cohort, "time": str(index + 1), "event": str(int(index % 2 == 0)),
                             "endpoint": "PFS" if task == "tcga" else "RFS" if cohort == "METABRIC" else "OS",
                             "time_unit": "days" if task in {"tcga", "breast"} else "months",
                             "fold": str(index // 2 + 1 if task == "tcga" else 0)})
        return rows

    def add(self, task, family, state, cohorts, *, group=None, route="direct", correction="none", pseudo=()):
        branch = "tcga" if task == "tcga" else "lodo" if group else "external"
        heads = ["bilinear", "mean", "max"] if family == "m1000" else ["cox", "cox_bic"] if family == "penalized_cox" else ["cox"]
        if family != "m1000":
            route = "native_source_coordinate"
        population = self.population(task, cohorts)
        job_id = f"{len(self.jobs):04d}_{family}_{branch}"
        job = dict(task=task, branch=branch, family=family, state=state, route=route,
                   correction=correction, heads=heads, job_id=job_id)
        if branch == "tcga":
            job["cancer"] = "BRCA"
        elif branch == "lodo":
            job.update(heldout_group=group, heldout_datasets=cohorts,
                       train_ids=[f"{task}_training_0", f"{task}_training_1"],
                       test_ids=[row["sample_id"] for row in population])
        else:
            job.update(training_dataset="TCGA_BRCA" if task == "breast" else "TCGA-COAD",
                       external_datasets=cohorts, scoring_routes=["direct", "pseudo_tpm_microarrays_only"] if family == "m1000" else [route])
        self.jobs.append(job)
        job_dir = self.root / task / "outputs" / job_id
        write_json(job_dir / "complete.json", {"fixture_job": job_id, "status": "complete"})
        completion_hash = digest(job_dir / "complete.json")
        for fold in (range(1, 6) if branch == "tcga" else [0]):
            testing = [row for row in population if int(row["fold"]) == fold]
            training = [row["sample_id"] for row in population if int(row["fold"]) != fold] if fold else [f"{task}_training_0", f"{task}_training_1"]
            training_events = 4 if fold else 1
            for head in heads:
                fit_dir = job_dir / "fits"
                if fold:
                    fit_dir /= f"fold_{fold}"
                fit_dir /= head
                head_hash = hashlib.sha256(f"{job_id}/{head}/{fold}".encode()).hexdigest()
                meta = dict(job=job, head=head, fold=fold, head_sha256=head_hash, train_ids=training,
                            test_ids=[row["sample_id"] for row in testing], n_training=len(training),
                            training_events=training_events, test_outcomes_used_for_fitting=False, prediction_replay=True)
                write_json(fit_dir / "fit_meta.json", meta)
                origin = dict(source_run="preserved_original", source_code_identity="a" * 64,
                              source_job_id=job_id, source_job_identity="b" * 64,
                              source_completion_sha256=completion_hash, input_correction="fixture_accepted",
                              head_sha256=head_hash)
                coverage = dict(task=task, branch=branch, family=family, state=state, head=head, fold=str(fold),
                                job_id=job_id, fit_directory=str(fit_dir.relative_to(self.package)), **origin,
                                training_n=str(len(training)), training_events=str(training_events), test_n=str(len(testing)), new_fit="True")
                self.coverage.append(coverage)
                preds = []
                for row in testing:
                    pred = dict(task=task, branch=branch, **row, risk=str(float(row["time"]) / 3),
                                family=family, model=browse._model(job, head), state=state, head=head, route=route,
                                correction=correction, **origin)
                    preds.append(pred)
                    self.predictions.append(pred)
                write_csv(fit_dir / "predictions.csv", preds)
                if pseudo:
                    score_dir = job_dir / "scores/pseudo_tpm" / head
                    scored = [{**pred, "route": "pseudo_tpm", "risk": str(float(pred["risk"]) + .1)}
                              for pred in preds if pred["cohort"] in pseudo]
                    write_csv(score_dir / "predictions.csv", scored)
                    write_json(score_dir / "score_meta.json", dict(head_sha256=head_hash,
                        new_fit_performed=False, target_outcomes_used=False, test_ids=[row["sample_id"] for row in scored]))
                    self.predictions.extend(scored)

    def historical(self):
        for model, (route, baseline, directory) in browse.HISTORICAL.items():
            rows = self.population("tcga", ["TCGA_BRCA"])
            original = [{key: row[key] for key in ("fold", "patient_id", "time", "event")} |
                        {"risk": str(float(row["time"]) * (-.2 if "bic" in model else .1))} for row in rows]
            path = self.canonical / "tcga/baselines" / baseline / "historical" / directory / "BRCA_glmnet_cox_predictions.csv"
            write_csv(path, original)
            for row, old in zip(rows, original):
                self.predictions.append(dict(task="tcga", branch="tcga", **row, risk=old["risk"],
                    family="penalized_cox", model=model, state="historical", head="elastic_net_cox", route=route,
                    correction="none", source_run="historical_preserved", source_code_identity="c" * 64,
                    source_job_id="historical_BRCA", source_job_identity="historical_import",
                    source_completion_sha256=digest(path), input_correction="historical_metric_direction_corrected",
                    head_sha256="historical_weights_not_archived"))

    def write_reports(self):
        write_json(self.root / "workflow/config/jobs.json", self.jobs)
        self.metrics = []
        cells = {}
        for row in self.predictions:
            cells.setdefault(tuple(row[name] for name in browse.CELL_FIELDS), []).append(row)
        for rows in cells.values():
            row = rows[0]
            self.metrics.append({name: row[name] for name in [*browse.CELL_FIELDS, "branch", "family", "state", "head", "endpoint", "time_unit"]} |
                dict(n_patients=str(len(rows)), n_events=str(sum(int(x["event"]) for x in rows)), cindex="0.6", estimate="0.65", status="ok"))
        write_csv(self.root / "reports/fit_coverage.csv", self.coverage)
        write_csv(self.root / "reports/metrics.csv", self.metrics)
        write_csv(self.root / "reports/predictions.csv.gz", self.predictions)
        write_json(self.root / "reports/expected_counts.json", dict(array_units=len(self.jobs),
                   new_final_heads=len(self.coverage), expected_final_metric_cells=len(self.metrics)))


class BrowseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".browse-tests-", dir=Path(__file__).parent)
        self.fixture = Fixture(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def build(self, **kwargs):
        return browse.build_browse_views(self.fixture.root, package_root=self.fixture.package, **kwargs)

    def assert_rejected(self, message):
        with self.assertRaisesRegex(browse.BrowseError, message):
            self.build()

    def test_full_views_shared_fits_routes_and_historical_links(self):
        f = self.fixture
        tcga = f.root / "tcga/outputs/by_cancer/BRCA"
        tcga.mkdir(parents=True)
        preserved = {}
        for job in f.jobs:
            if job["task"] == "tcga":
                link = tcga / browse._method(job)
                target = f.root / "tcga/outputs" / job["job_id"]
                link.symlink_to(os.path.relpath(target, tcga))
                preserved[link] = (str(link.readlink()), link.lstat().st_ino)
        result = self.build()
        self.assertEqual(result["accepted_fitted_heads"], len(f.coverage))
        self.assertEqual(result["metric_rows"], len(f.metrics))
        self.assertEqual(result["prediction_rows"], len(f.predictions))
        self.assertEqual(result["view_count"], 11)
        self.assertEqual(result["link_count"], 24)
        for link, before in preserved.items():
            self.assertEqual((str(link.readlink()), link.lstat().st_ino), before)
        for link in result["links"]:
            path = f.root / link["path"]
            self.assertTrue(path.is_symlink())
            self.assertFalse(path.readlink().is_absolute())
            self.assertEqual(path.resolve(), f.package / link["canonical_target"])
        for model in browse.HISTORICAL:
            self.assertTrue((tcga / (model + ".csv")).is_file())
        first = f.root / "melanoma/outputs/by_cohort/liu_2019_pd1/models/none/native_source_coordinate/raw_glmnet"
        second = f.root / "melanoma/outputs/by_cohort/vanallen_2015_ctla4/models/none/native_source_coordinate/raw_glmnet"
        self.assertEqual(first.resolve(), second.resolve())
        for cohort in ["liu_2019_pd1", "vanallen_2015_ctla4"]:
            _, rows = browse._csv(f.root / f"melanoma/outputs/by_cohort/{cohort}/fit_index.csv")
            raw = [x for x in rows if x["family"] == "penalized_cox"]
            self.assertEqual({x["head"] for x in raw}, {"cox", "cox_bic"})
            self.assertEqual({x["test_n"] for x in raw}, {"4"})
            self.assertEqual({x["cohort_prediction_n"] for x in raw}, {"2"})
        sarc1 = f.root / "soft_tissue_sarcoma/outputs/by_cohort/GSE40018/models/combat_train_only/pseudo_tpm/m1000_best_step558000"
        sarc2 = f.root / "soft_tissue_sarcoma/outputs/by_cohort/GSE40021/models/combat_train_only/pseudo_tpm/m1000_best_step558000"
        self.assertEqual(sarc1.resolve(), sarc2.resolve())
        self.assertFalse((f.root / "breast/outputs/by_cohort/SCANB_GSE96058/models/none/pseudo_tpm").exists())
        self.assertFalse((f.root / "colon/outputs/by_cohort/SILU/models/none/pseudo_tpm").exists())
        _, index = browse._csv(f.root / "breast/outputs/by_cohort/METABRIC/fit_index.csv")
        scored = [x for x in index if x["route"] == "pseudo_tpm"]
        self.assertTrue(all("/scores/pseudo_tpm/" in x["prediction_file"] for x in scored))
        pseudo_link = f.root / "breast/outputs/by_cohort/METABRIC/models/none/pseudo_tpm/m1000_epoch0"
        self.assertEqual(pseudo_link.resolve(), f.package / scored[0]["job_directory"] / "scores/pseudo_tpm")
        self.assertNotEqual(pseudo_link.resolve(), f.package / scored[0]["job_directory"])
        self.assertTrue(all(x["new_fit"] == "True" for x in scored))
        self.assertTrue(all(json.loads(x["shared_fit_cohorts"]) == ["METABRIC", "SCANB_GSE96058"] for x in scored))
        check = self.build(validate_only=True)
        self.assertEqual(check["status"], "verified")

    def test_staging_links_are_calculated_for_final_location(self):
        f = self.fixture
        staging = f.package / "transaction/publish"
        shutil.copytree(f.root / "reports", staging / "reports")
        shutil.copytree(f.root / "workflow/config", staging / "workflow/config")
        mappings = {}
        for job in f.jobs:
            canonical = f.root / job["task"] / "outputs" / job["job_id"]
            previous = f.package / "prior_run" / job["task"] / "outputs" / job["job_id"]
            previous.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(canonical, previous)
            mappings[str(canonical.relative_to(f.package))] = str(previous)
        old_bic = f.package / "prior_run/historical_bic"
        bic = f.canonical / "tcga/baselines/penalized_cox_bic"
        shutil.move(bic, old_bic)
        mappings[str(bic.relative_to(f.package))] = str(old_bic)
        result = self.build(source_root=staging, output_root=staging, staged_assets=mappings)
        for item in result["links"]:
            link = staging / item["path"]
            target = f.package / item["canonical_target"]
            self.assertEqual(str(link.readlink()), os.path.relpath(target, (f.root / item["path"]).parent))
        self.assertTrue(result["targets_checked_with_staging_map"])
        self.build(source_root=staging, output_root=staging, staged_assets=mappings, validate_only=True)
        self.assertFalse((f.root / "melanoma/outputs/by_cohort").exists())

    def test_fresh_nested_run_uses_shared_historical_root(self):
        other = Path(self.temporary.name) / "fresh"
        f = Fixture(other, nested=True)
        result = browse.build_browse_views(f.root)
        historical = [row for row in result["links"] if row["path"].endswith(".csv")]
        self.assertEqual(len(historical), 2)
        self.assertTrue(all(row["canonical_target"].startswith("survival_complete/tcga/baselines/") for row in historical))
        self.assertTrue(all("runs/fresh_fixture" in row["canonical_target"] for row in result["links"] if not row["path"].endswith(".csv")))
        browse.build_browse_views(f.root, validate_only=True)

    def test_duplicate_prediction_rejected_before_publishing(self):
        f = self.fixture
        write_csv(f.root / "reports/predictions.csv.gz", [*f.predictions, f.predictions[0]])
        self.assert_rejected("Duplicate final prediction")
        self.assertFalse((f.root / "melanoma/outputs/by_cohort").exists())

    def test_duplicate_fit_and_metric_keys_rejected(self):
        f = self.fixture
        write_csv(f.root / "reports/fit_coverage.csv", [*f.coverage, f.coverage[0]])
        self.assert_rejected("duplicate fit key")
        write_csv(f.root / "reports/fit_coverage.csv", f.coverage)
        write_csv(f.root / "reports/metrics.csv", [*f.metrics, f.metrics[0]])
        self.assert_rejected("duplicate metric key")

    def test_unexpected_cohort_and_pseudo_route_rejected(self):
        f = self.fixture
        rows = copy.deepcopy(f.predictions)
        rows[0]["cohort"] = "unapproved_cohort"
        write_csv(f.root / "reports/predictions.csv.gz", rows)
        self.assert_rejected("Unexpected cohort/model filter")
        rows = copy.deepcopy(f.predictions)
        row = next(x for x in rows if x["task"] == "breast" and x["family"] == "penalized_cox")
        row["route"] = "pseudo_tpm"
        write_csv(f.root / "reports/predictions.csv.gz", rows)
        self.assert_rejected("Pseudo-TPM view lacks")

    def test_wrong_origin_or_head_hash_rejected(self):
        f = self.fixture
        rows = copy.deepcopy(f.coverage)
        rows[0]["source_completion_sha256"] = "0" * 64
        write_csv(f.root / "reports/fit_coverage.csv", rows)
        self.assert_rejected("completion hash mismatch")
        rows = copy.deepcopy(f.coverage)
        rows[0]["head_sha256"] = "0" * 64
        write_csv(f.root / "reports/fit_coverage.csv", rows)
        self.assert_rejected("head identity differs")

    def test_path_escape_missing_target_and_unsafe_component_rejected(self):
        f = self.fixture
        rows = copy.deepcopy(f.coverage)
        rows[0]["fit_directory"] = "../outside/fits/bilinear"
        write_csv(f.root / "reports/fit_coverage.csv", rows)
        self.assert_rejected("Noncanonical fit_directory")
        write_csv(f.root / "reports/fit_coverage.csv", f.coverage)
        meta = f.package / f.coverage[0]["fit_directory"] / "fit_meta.json"
        meta.unlink()
        with self.assertRaises(FileNotFoundError):
            self.build()
        jobs = copy.deepcopy(f.jobs)
        jobs[0]["job_id"] = "../escape"
        write_json(f.root / "workflow/config/jobs.json", jobs)
        self.assert_rejected("Unsafe job ID")

    def test_historical_risk_direction_cannot_change(self):
        f = self.fixture
        rows = copy.deepcopy(f.predictions)
        row = next(x for x in rows if x["model"] == "historical_glmnet_cox_bic_alpha05")
        row["risk"] = str(-float(row["risk"]))
        write_csv(f.root / "reports/predictions.csv.gz", rows)
        self.assert_rejected("risk signs must remain unchanged")

    def test_verify_detects_tampered_subset_and_extra_view(self):
        f = self.fixture
        self.build()
        subset = f.root / "breast/outputs/by_cohort/METABRIC/metrics.csv"
        fields, rows = browse._csv(subset)
        rows[0]["cindex"] = "0.9"
        write_csv(subset, rows, fields)
        with self.assertRaisesRegex(browse.BrowseError, "Browser table differs"):
            self.build(validate_only=True)
        self.build()
        (f.root / "breast/outputs/by_cohort/unapproved").mkdir()
        with self.assertRaisesRegex(browse.BrowseError, "Unexpected cohort directories"):
            self.build(validate_only=True)

    def test_wrong_existing_link_cannot_be_replaced_and_build_is_deterministic(self):
        f = self.fixture
        result = self.build()
        subset = f.root / "melanoma/outputs/by_cohort/liu_2019_pd1/predictions.csv.gz"
        original = subset.read_bytes()
        self.build()
        self.assertEqual(subset.read_bytes(), original)
        link = f.root / result["links"][0]["path"]
        link.unlink()
        link.symlink_to(f.root)
        self.assert_rejected("different target")

    def test_unexpected_empty_route_and_escaping_output_parent_rejected(self):
        f = self.fixture
        self.build()
        extra = f.root / "breast/outputs/by_cohort/METABRIC/models/none/unapproved_route"
        extra.mkdir()
        self.assert_rejected("Unexpected browser directory")
        extra.rmdir()
        outside = Path(self.temporary.name) / "outside_package"
        outside.mkdir()
        alias = f.package / "escaping_alias"
        alias.symlink_to(outside)
        with self.assertRaisesRegex(browse.BrowseError, "Resolved output root escapes"):
            self.build(output_root=alias / "output")
        report = f.root / "reports/metrics.csv"
        outside_report = outside / "metrics.csv"
        shutil.move(report, outside_report)
        report.symlink_to(outside_report)
        self.assert_rejected("Report source escapes")


if __name__ == "__main__":
    unittest.main()
