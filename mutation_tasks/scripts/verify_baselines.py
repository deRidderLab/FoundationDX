"""Validate the published Figure 2 baselines without fitting or inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from collect_results import summarize
from downstream import cached_embedding_path
from protocol import BASELINES, KEYS, OUTPUTS, fold_split, read_csv, validate_metrics, validate_predictions


def validate_labels(directory: Path, train: pd.DataFrame, test: pd.DataFrame) -> None:
    labels = read_csv(directory / "labels.csv")
    for name, expected in (("train", train), ("test", test)):
        ids = (directory / f"{name}_sample_ids.txt").read_text().splitlines()
        actual = labels.loc[labels.split.eq(name), ["patient_id", "y"]].reset_index(drop=True)
        if ids != expected.patient_id.tolist() or not actual.equals(expected):
            raise ValueError(f"Wrong {name} patient IDs or labels in {directory}")
    if len(labels) != len(train) + len(test):
        raise ValueError(f"Unexpected rows in {directory / 'labels.csv'}")


def read_native_cache(model_cfg: dict, cancer: str) -> pd.DataFrame:
    path = cached_embedding_path(model_cfg, cancer)
    frame = pd.read_csv(path)
    identifier = "patient_id" if "patient_id" in frame else "barcode"
    frame["patient_id"] = frame[identifier].astype(str).str[:12]
    genes = [name for name in frame if name.startswith("emb_")]
    if not genes:
        raise ValueError(f"No embedding columns in {path}")
    return frame.drop_duplicates("patient_id", keep="first").set_index("patient_id")[genes]


def validate_native_cache(directory: Path, cache: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> None:
    for split, frame in (("train", train), ("test", test)):
        archived = np.load(directory / f"{split}_native_embeddings.npy", allow_pickle=False)
        expected = cache.loc[frame.patient_id].to_numpy(dtype=np.float32)
        if not np.isfinite(expected).all() or not np.array_equal(archived, expected):
            raise ValueError(f"Cached values differ from {split} embeddings in {directory}")


def baseline_directory(root: Path, model: str, task: str, fold: int) -> Path:
    kind = "artifacts" if model == "raw_expression" else "embeddings"
    return root / kind / model / task / f"fold_{fold}"


def verify_baselines(
    cfg: dict, panel: pd.DataFrame, folds: pd.DataFrame, *, root: Path = OUTPUTS
) -> dict:
    tasks = panel.set_index("task_id")
    model_configs = {row["name"]: row for row in cfg["models"]}
    expected_splits = list(folds[["task_id", "fold"]].drop_duplicates().itertuples(index=False, name=None))
    fold_contexts = {
        (task_id, fold): fold_split(rows, fold)
        for task_id, rows in folds.groupby("task_id", sort=False)
        for fold in sorted(rows.fold.unique())
    }
    counts = {}
    for model, heads in BASELINES.items():
        print(f"[VALIDATE] {model}", flush=True)
        directory = root / "metrics" / model
        metrics = read_csv(directory / "fold_metrics.csv")
        predictions = read_csv(directory / "predictions.csv")
        expected = {(model, head, task, fold) for task, fold in expected_splits for head in heads}
        metrics_by_key = metrics.set_index(KEYS, verify_integrity=True)
        groups = predictions.groupby(KEYS, sort=False, dropna=False)
        if set(metrics_by_key.index) != expected or set(groups.indices) != expected:
            raise ValueError(f"Wrong task/fold/head coverage in {directory}")
        caches = {}
        if model.endswith("_tcga"):
            model_cfg = model_configs[model]
            caches = {cancer: read_native_cache(model_cfg, cancer) for cancer in sorted(tasks.cancer.unique())}
        for task_id, fold in expected_splits:
            train, test = fold_contexts[task_id, fold]
            task = tasks.loc[task_id]
            context = baseline_directory(root, model, task_id, fold)
            validate_labels(context, train, test)
            if caches:
                validate_native_cache(context, caches[task.cancer], train, test)
            for head in heads:
                key = (model, head, task_id, fold)
                observed = groups.get_group(key).sort_values("patient_id")
                metric = metrics_by_key.loc[key]
                if (metric.cancer, metric.target) != (task.cancer, task.target):
                    raise ValueError(f"Wrong cancer or target metadata for {key}")
                if not (observed.cancer.eq(task.cancer) & observed.target.eq(task.target)).all():
                    raise ValueError(f"Wrong prediction cancer or target for {key}")
                validate_predictions(observed, test, str(key))
                validate_metrics(metric, observed, str(key))
                artifact = read_csv(context / head / "test_predictions.csv").sort_values("patient_id")
                validate_predictions(artifact, test, str(context / head))
                if not np.allclose(artifact.probability, observed.probability, rtol=0, atol=1e-9):
                    raise ValueError(f"Fold predictions differ from the published table for {key}")
        archived = read_csv(directory / "summary.csv")
        pd.testing.assert_frame_equal(archived, summarize(metrics).reset_index(drop=True), rtol=0, atol=1e-12)
        counts[model] = {
            "fold_metrics": len(metrics),
            "predictions": len(predictions),
            "heads": list(heads),
        }
    return counts
