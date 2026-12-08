"""Collect and verify the paper tables and plots from the locked run."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from collect_results import collect, expected_metric_index, summarize
from common import file_sha256, write_json
from embed_m1000 import cache_directory, cache_identity, prepared_identity
from fit_m1000 import head_directory, head_identity, read_completed_head
from make_plots import plot
from protocol import (
    HEADS,
    IMPORT_MANIFEST,
    KEYS,
    MANIFESTS,
    METHODS,
    MODEL,
    N_FOLDS,
    N_SAMPLE_ROWS,
    N_TASKS,
    OUTPUTS,
    PREDICTION_COLUMNS,
    RECEIPT,
    ROOT,
    committed,
    config,
    exclusive,
    file_records,
    fold_split,
    panel_and_folds,
    read_csv,
    read_json,
    run_identity,
    verify_files,
)


RELEASE = MANIFESTS / "release.json"
BASELINE_VALIDATION = MANIFESTS / "baseline_validation.json"


def verified_m1000_tables(panel: pd.DataFrame, folds: pd.DataFrame, run: str):
    cache_shas = {}
    for cancer, group in folds.groupby("cancer", sort=True):
        ids = sorted(group.patient_id.unique())
        prepared = OUTPUTS / "prepared" / cancer
        cache = cache_directory(cancer)
        if committed(prepared, prepared_identity(cancer, ids, run)) is None:
            raise FileNotFoundError(prepared)
        if committed(cache, cache_identity(cancer, ids, run)) is None:
            raise FileNotFoundError(cache)
        cache_shas[cancer] = file_sha256(cache / RECEIPT)
    metrics, predictions = [], []
    for _, task in panel.iterrows():
        group = folds[folds.task_id.eq(task.task_id)]
        for fold in range(1, N_FOLDS + 1):
            train, test = fold_split(group, fold)
            for head in HEADS:
                expected = head_identity(task, fold, head, train, test, run, cache_shas[task.cancer])
                directory = head_directory(task.task_id, fold, head)
                result = read_completed_head(directory, expected, train, test)
                if result is None:
                    raise FileNotFoundError(directory)
                metric, prediction = result
                metrics.append(metric)
                predictions.append(
                    prediction.assign(
                        model=MODEL, head=head, task_id=task.task_id, cancer=task.cancer, target=task.target, fold=fold
                    )[PREDICTION_COLUMNS]
                )
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True)


def verify_result_tables(cfg: dict, panel: pd.DataFrame, folds: pd.DataFrame) -> dict:
    root = OUTPUTS / "results"
    metrics = read_csv(root / "all_fold_metrics.csv")
    predictions = read_csv(root / "all_predictions.csv")
    summary = read_csv(root / "all_summary_long.csv")
    expected = expected_metric_index(cfg, panel, folds).set_index(KEYS, verify_integrity=True).sort_index()
    actual = metrics.set_index(KEYS, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(actual[["cancer", "target"]], expected[["cancer", "target"]])
    if not np.isfinite(metrics[["auc", "auprc"]]).all(axis=None):
        raise ValueError("The collected fold metrics contain nonfinite values")
    methods = sum(len(heads) for heads in METHODS.values())
    expected_counts = (N_TASKS * N_FOLDS * methods, N_SAMPLE_ROWS * methods, N_TASKS * methods)
    if (len(metrics), len(predictions), len(summary)) != expected_counts:
        raise ValueError("The paper tables do not have the expected row counts")
    if predictions.duplicated([*KEYS, "patient_id"]).any():
        raise ValueError("Duplicate patient prediction in the paper tables")
    prediction_keys = set(predictions.groupby(KEYS, dropna=False).indices)
    if prediction_keys != set(expected.index):
        raise ValueError("The collected predictions cover different folds from the locked methods")
    labels = predictions.merge(
        folds[["task_id", "fold", "patient_id", "y", "cancer", "target"]],
        on=["task_id", "fold", "patient_id"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_locked"),
    )
    if not all(labels[col].eq(labels[f"{col}_locked"]).all() for col in ("y", "cancer", "target")):
        raise ValueError("The collected predictions disagree with the locked patients or labels")
    if not np.isfinite(predictions.probability).all() or not predictions.probability.between(0, 1).all():
        raise ValueError("The collected predictions contain invalid probabilities")
    pd.testing.assert_frame_equal(summary, summarize(metrics), rtol=0, atol=1e-12)
    if not read_csv(root / "missing_expected_metrics.csv").empty:
        raise ValueError("Expected fold metrics are missing from the release")
    if {p.name for p in (OUTPUTS / "metrics").iterdir() if p.is_dir()} != set(METHODS):
        raise ValueError("The metrics directory contains an unexpected model")
    return dict(zip(("fold_metric_rows", "prediction_rows", "summary_rows"), expected_counts, strict=True))


def write_paper_sources() -> None:
    results = OUTPUTS / "results"
    paired = read_csv(results / "delta_vs_raw.csv")
    paired = paired[~(paired.model.eq("raw_expression") & paired["head"].eq("logreg"))]
    grouped = paired.groupby(["model", "head"], sort=True)
    grouped.agg(
        n_tasks=("task_id", "nunique"),
        mean_task_auprc=("mean_auprc", "mean"),
        mean_paired_delta_auprc=("delta_auprc_vs_raw", "mean"),
        sd_paired_delta_auprc=("delta_auprc_vs_raw", "std"),
        n_higher_auprc=("delta_auprc_vs_raw", lambda s: int(s.gt(0).sum())),
        n_equal_auprc=("delta_auprc_vs_raw", lambda s: int(s.eq(0).sum())),
        n_lower_auprc=("delta_auprc_vs_raw", lambda s: int(s.lt(0).sum())),
    ).reset_index().to_csv(results / "paired_summary_vs_raw_lr.csv", index=False)
    (results / "methods.md").write_text(
        "# TCGA mutation benchmark methods\n\n"
        "The Figure 2 panel contains 100 cancer–driver mutation pairs across 16 TCGA cancers and 49 genes. "
        "Eligibility required at least 100 expression–mutation overlaps, at least 50 mutation-positive patients, "
        "and enough wild-type patients for the five stratified outer folds. Pairs were ranked by positive "
        "count, then prevalence, with cancer and target names as tie-breakers. Patient identifiers, binary "
        "labels, and fold membership are frozen in the accompanying tables.\n\n"
        "M1000 128D used the frozen ARCHS4-pretrained checkpoint at 558,000 steps (epoch 775, seed 0). "
        "It was selected by minimum combined pretraining validation loss through step 576,000. "
        "Model inputs were ordered over the 19,205 checkpoint genes and transformed with log1p TPM and "
        "the frozen ARCHS4 training-gene statistics. Encoder inference and native PMA used float32. "
        "The remaining token heads used the stored float16 contextual embeddings converted to float32 for computation.\n\n"
        "The PMA, mean, and max pooling heads used logistic regression with outer-training-only tuning. "
        "Trainable attention selected the median inner-fold best epoch and refit on the full outer training set. "
        "Bilinear rank and learning rate and dual PCA components and logistic regression regularization "
        "were selected within the outer training set. Dual PCA was fitted separately inside each inner "
        "subtraining split. The attention inner splits used seed 0 plus the outer fold number, following Figure 2.\n\n"
        "The raw-expression logistic regression and random forest, ARCHS4 autoencoder, BulkRNABERT, and "
        "BulkFormer are the original Figure 2 baselines. Their predictions, labels, and metrics were "
        "verified against the copied fold artifacts. AUPRC is the trapezoidal integral of the precision–recall "
        "curve. Each task summary equally weights its five held-out fold scores. Paired deltas subtract the "
        "raw-expression logistic regression summary for the same task. Binned plot error bars show the "
        "standard deviation of the paired task deltas within each bin.\n"
    )


def finalize(*, verify_only: bool) -> None:
    with exclusive("release"):
        cfg = config()
        run = run_identity()
        imported = read_json(IMPORT_MANIFEST)
        verify_files(ROOT, imported["files"])
        baseline_report = read_json(BASELINE_VALIDATION)
        if (
            baseline_report["import_manifest_sha256"] != file_sha256(IMPORT_MANIFEST)
            or baseline_report["training_performed"] is not False
            or not baseline_report["matched_cached_train_and_test_values"]
            or sum(row["fold_metrics"] for row in baseline_report["baselines"].values()) != 2500
        ):
            raise ValueError("Missing validation evidence for the imported Figure 2 baselines")
        panel, folds = panel_and_folds()
        metrics, predictions = verified_m1000_tables(panel, folds, run["signature"])
        model_dir = OUTPUTS / "metrics" / MODEL
        if RELEASE.exists():
            record = read_json(RELEASE)
            if record["run_signature"] != run["signature"]:
                raise ValueError("The paper release belongs to a different run")
            verify_files(ROOT, record["files"])
        elif verify_only:
            raise FileNotFoundError(RELEASE)
        else:
            model_dir.mkdir(parents=True, exist_ok=True)
            metrics.to_csv(model_dir / "fold_metrics.csv", index=False)
            predictions.to_csv(model_dir / "predictions.csv", index=False)
            summarize(metrics).to_csv(model_dir / "summary.csv", index=False)
            if collect(cfg) != 0:
                raise ValueError("The Figure 2 collector found incomplete metrics")
            write_paper_sources()
            plot(cfg)
        counts = verify_result_tables(cfg, panel, folds)
        pd.testing.assert_frame_equal(read_csv(model_dir / "predictions.csv"), predictions, check_exact=True)
        # Some float fields may round-trip through CSV's text representation.
        pd.testing.assert_frame_equal(read_csv(model_dir / "fold_metrics.csv"), metrics, rtol=0, atol=1e-12)
        if not RELEASE.exists():
            files = file_records(
                ROOT,
                [
                    *model_dir.glob("*.csv"), *(OUTPUTS / "results").glob("*"), *(OUTPUTS / "plots").glob("*"),
                    BASELINE_VALIDATION, MANIFESTS / "collection_manifest.json",
                ],
            )
            write_json(
                RELEASE,
                {
                    "status": "verified",
                    "run_signature": run["signature"],
                    "baseline_fold_rows_validated": 2500,
                    "m1000_fold_rows": len(metrics),
                    "counts": counts,
                    "files": files,
                },
            )
        print(f"[VERIFIED] Paper release {counts}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    finalize(verify_only=parser.parse_args().verify_only)


if __name__ == "__main__":
    main()
