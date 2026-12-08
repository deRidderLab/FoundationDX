"""Fit or validate all Figure 2 heads for one locked M1000 task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from common import file_sha256, write_json
from downstream import (
    eval_logreg_head,
    metric_row,
    train_attention_head,
    train_bilinear,
    train_dual_pca_logreg,
    write_fold_labels,
    write_sample_ids,
    write_test_predictions,
)
from embed_m1000 import cache_directory, cache_identity
from protocol import (
    HEADS,
    MODEL,
    OUTPUTS,
    RECEIPT,
    atomic_directory,
    committed,
    config,
    exclusive,
    fold_split,
    panel_and_folds,
    read_csv,
    read_json,
    require_gpu,
    run_identity,
    save_receipt,
    signature,
    validate_metrics,
    validate_predictions,
)
from verify_baselines import validate_labels


POOLED = ("pma_native", "mean", "max")


def head_directory(task_id: str, fold: int, head: str) -> Path:
    return OUTPUTS / "embeddings" / MODEL / task_id / f"fold_{fold}" / head


def head_identity(
    task: pd.Series, fold: int, head: str, train: pd.DataFrame, test: pd.DataFrame, run: str, cache_sha256: str
) -> dict:
    return {
        "run": run,
        "representation_receipt_sha256": cache_sha256,
        "model": MODEL,
        "task_id": str(task.task_id),
        "cancer": str(task.cancer),
        "target": str(task.target),
        "fold": int(fold),
        "head": head,
        "train_ids_labels_sha256": signature(train.to_dict("records")),
        "test_ids_labels_sha256": signature(test.to_dict("records")),
    }


def read_completed_head(directory: Path, expected: dict, train: pd.DataFrame, test: pd.DataFrame):
    if committed(directory, expected) is None:
        return None
    validate_labels(directory, train, test)
    predictions = read_csv(directory / "test_predictions.csv")
    metrics = read_json(directory / "fold_metrics.json")
    fields = ("model", "head", "task_id", "fold", "cancer", "target")
    if any(metrics[field] != expected[field] for field in fields):
        raise ValueError(f"Wrong metric identity in {directory}")
    validate_predictions(predictions, test, str(directory))
    validate_metrics(SimpleNamespace(**metrics), predictions, str(directory))
    return metrics, predictions


def fit_head(
    head: str, x_train: np.ndarray, x_test: np.ndarray, train: pd.DataFrame, test: pd.DataFrame,
    cfg: dict, outdir: Path, fold: int
) -> tuple[np.ndarray, dict]:
    y_train, y_test = train.y.to_numpy(dtype=np.int64), test.y.to_numpy(dtype=np.int64)
    model_cfg = next(row for row in cfg["models"] if row["name"] == MODEL)
    if head in POOLED:
        probability, metadata = eval_logreg_head(
            x_train,
            y_train,
            x_test,
            y_test,
            cfg,
            feature_standardize=model_cfg["downstream"]["head_feature_standardize"],
            outdir=outdir,
            save_feature_matrices=cfg["runtime"]["save_head_feature_matrices"],
        )
        return probability, {**metadata, "c_grid": json.dumps(metadata["c_grid"])}
    if head == "trainable_attention":
        probability, metadata = train_attention_head(
            x_train,
            y_train,
            x_test,
            y_test,
            cfg,
            outdir,
            seed=cfg["seed"] + fold,
            train_ids=train.patient_id.tolist(),
            test_ids=test.patient_id.tolist(),
        )
        return probability, {
            "selected_final_epochs": metadata["selected_final_epochs"],
            "inner_auc": metadata["mean_inner_val_auc"],
        }
    if head == "bilinear":
        probability, params, inner_auc = train_bilinear(x_train, y_train, x_test, y_test, cfg, outdir)
        return probability, {
            "best_rank": params["rank"],
            "best_lr": params["lr"],
            "best_params": json.dumps(params, sort_keys=True),
            "inner_auc": inner_auc,
        }
    if head == "dual_pca_logreg":
        probability, metadata = train_dual_pca_logreg(x_train, y_train, x_test, y_test, cfg, outdir)
        fields = ("best_n_components", "best_c", "inner_auc", "feature_standardize")
        return probability, {field: metadata[field] for field in fields}
    raise ValueError(f"Unknown M1000 head {head}")


def compute(
    destination: Path, identity: dict, x_train: np.ndarray, x_test: np.ndarray,
    train: pd.DataFrame, test: pd.DataFrame, task: pd.Series, cfg: dict
) -> None:
    fold, head = identity["fold"], identity["head"]
    train_ids, test_ids = train.patient_id.tolist(), test.patient_id.tolist()
    y_train, y_test = train.y.to_numpy(dtype=np.int64), test.y.to_numpy(dtype=np.int64)
    with atomic_directory(destination) as temporary:
        probability, extra = fit_head(head, x_train, x_test, train, test, cfg, temporary, fold)
        prediction_file = temporary / "test_predictions.csv"
        write_test_predictions(prediction_file, test_ids, y_test, probability)
        predictions = read_csv(prediction_file)
        validate_predictions(predictions, test, str(destination))
        metric = metric_row(MODEL, head, task, fold, y_test, predictions.probability.to_numpy(), extra)
        validate_metrics(SimpleNamespace(**metric), predictions, str(destination))
        write_json(temporary / "fold_metrics.json", metric)
        write_sample_ids(temporary / "train_sample_ids.txt", train_ids)
        write_sample_ids(temporary / "test_sample_ids.txt", test_ids)
        write_fold_labels(temporary / "labels.csv", train_ids, y_train, test_ids, y_test)
        save_receipt(temporary, identity)


def fit_task(index: int) -> None:
    cfg = config()
    run = run_identity()["signature"]
    panel, folds = panel_and_folds()
    if not 0 <= index < len(panel):
        raise ValueError(f"Invalid task array index {index}")
    task = panel.iloc[index]
    rows = folds[folds.task_id.eq(task.task_id)]
    cancer_ids = sorted(folds.loc[folds.cancer.eq(task.cancer), "patient_id"].unique())
    cache_path = cache_directory(task.cancer)
    expected_cache = cache_identity(task.cancer, cancer_ids, run)
    # The extraction and collection stages read and hash each cancer cache.
    # Each task verifies the manifest and sizes before mapping shared arrays.
    if committed(cache_path, expected_cache, hash_content=False) is None:
        raise FileNotFoundError(cache_path)
    if read_json(cache_path / "patients.json") != cancer_ids:
        raise ValueError(f"Wrong patient order for {task.cancer} cached representations")
    cache_sha = file_sha256(cache_path / RECEIPT)
    patient_rows = {patient: i for i, patient in enumerate(cancer_ids)}

    with exclusive(f"fit_{task.task_id}"):
        gpu_ready = False
        representations = {}
        for fold in sorted(rows.fold.unique()):
            train, test = fold_split(rows, fold)
            train_indices = [patient_rows[pid] for pid in train.patient_id]
            test_indices = [patient_rows[pid] for pid in test.patient_id]
            train_tokens = test_tokens = None
            for head in HEADS:
                expected = head_identity(task, fold, head, train, test, run, cache_sha)
                destination = head_directory(task.task_id, fold, head)
                status = f"{task.task_id} fold {fold} {head}"
                if read_completed_head(destination, expected, train, test) is not None:
                    print(f"[VALIDATED] {status}", flush=True)
                    continue
                if not gpu_ready:
                    require_gpu(cfg)
                    gpu_ready = True
                name = head if head in POOLED else "tokens"
                if name not in representations:
                    representations[name] = np.load(cache_path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                values = representations[name]
                if name == "tokens":
                    if train_tokens is None:
                        train_tokens, test_tokens = values[train_indices], values[test_indices]
                    x_train, x_test = train_tokens, test_tokens
                else:
                    x_train, x_test = values[train_indices], values[test_indices]
                print(f"[FIT] {status}", flush=True)
                compute(destination, expected, x_train, x_test, train, test, task, cfg)
                print(f"[COMPLETE] {status}", flush=True)
                del x_train, x_test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    fit_task(parser.parse_args().index)


if __name__ == "__main__":
    main()
