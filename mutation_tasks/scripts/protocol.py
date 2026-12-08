"""Locked Figure 2 splits and portable artifact identities."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

import numpy as np
import pandas as pd

from common import PACKAGE_ROOT, collect_software_versions, file_sha256, load_config, safe_auc, safe_auprc, seed_everything, write_json


ROOT = PACKAGE_ROOT
CONFIG = ROOT / "config/run_config.json"
PINS = ROOT / "config/import_pins.json"
OUTPUTS = ROOT / "outputs"
MANIFESTS = OUTPUTS / "manifest"
IMPORT_MANIFEST = MANIFESTS / "import_manifest.json"
RUN_IDENTITY = MANIFESTS / "run_identity.json"
BUNDLE = ROOT / "assets/m1000_558000"
MODEL = "m1000_128d_best_validation_step558000"
BASELINES = {
    "raw_expression": ("logreg", "random_forest"),
    "autoencoder_archs4": ("native",),
    "bulkrnabert_tcga": ("native",),
    "bulkformer_tcga": ("native",),
}
HEADS = ("pma_native", "mean", "max", "trainable_attention", "bilinear", "dual_pca_logreg")
METHODS = {**BASELINES, MODEL: HEADS}
N_TASKS = 100
N_FOLDS = 5
N_CANCERS = 16
N_SAMPLE_ROWS = 45158
N_PATIENTS = 6413
N_GENES = 19205
WIDTH = 128
KEYS = ["model", "head", "task_id", "fold"]
PREDICTION_COLUMNS = [*KEYS[:3], "cancer", "target", "fold", "patient_id", "y", "probability"]
RECEIPT = "receipt.json"


def read_json(path: Path):
    return json.loads(path.read_text())


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def signature(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def config() -> dict:
    cfg = load_config(CONFIG)
    expected_models = list(METHODS)[1:]
    if Path(cfg["output_root"]) != OUTPUTS or [model["name"] for model in cfg["models"]] != expected_models:
        raise ValueError("The mutation config must use the local outputs directory and the locked model roster")
    if (cfg["top_n_tasks"], cfg["outer_k"], cfg["inner_k"], cfg["seed"]) != (N_TASKS, N_FOLDS, 3, 0):
        raise ValueError("The mutation config must retain the Figure 2 CV protocol")
    return cfg


def assert_file(path: Path, expected: str | None = None, *, independent: bool = True) -> None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or (independent and info.st_nlink != 1):
        raise ValueError(f"Expected an independent regular file at {path}")
    if expected is not None and file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def file_records(directory: Path, paths) -> dict:
    records = {}
    for path in sorted(paths):
        assert_file(path)
        records[path.relative_to(directory).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
    return records


def verify_files(directory: Path, records: dict, *, hash_content: bool = True) -> None:
    for relative, record in records.items():
        path = directory / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
            raise ValueError(f"Invalid artifact path {path}")
        assert_file(path, record["sha256"] if hash_content else None)
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Size mismatch for {path}")


def save_receipt(directory: Path, identity: dict, **metadata) -> None:
    files = file_records(directory, (path for path in directory.rglob("*") if not path.is_dir()))
    if not files:
        raise ValueError(f"No artifacts to commit in {directory}")
    write_json(directory / RECEIPT, {"identity": identity, "files": files, **metadata})


def committed(directory: Path, identity: dict, *, hash_content: bool = True) -> dict | None:
    if not directory.exists():
        return None
    assert_file(directory / RECEIPT)
    receipt = read_json(directory / RECEIPT)
    if receipt["identity"] != identity:
        raise ValueError(f"Artifact identity mismatch in {directory}")
    observed = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if not p.is_dir()}
    if observed != {*receipt["files"], RECEIPT}:
        raise ValueError(f"Artifact inventory mismatch in {directory}")
    verify_files(directory, receipt["files"], hash_content=hash_content)
    return receipt


@contextmanager
def exclusive(name: str):
    locks = ROOT / "state/locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{name}.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def atomic_directory(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        yield temporary
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def panel_and_folds() -> tuple[pd.DataFrame, pd.DataFrame]:
    pins = read_json(PINS)["publication_files"]
    panel_rel = "tasks/task_panel_top100.csv"
    folds_rel = "folds/fold_assignments.csv"
    for relative in (panel_rel, folds_rel):
        assert_file(OUTPUTS / relative, pins[relative])
    panel = read_csv(OUTPUTS / panel_rel)
    folds = read_csv(OUTPUTS / folds_rel)
    if len(panel) != N_TASKS or panel.task_id.nunique() != N_TASKS or panel.cancer.nunique() != N_CANCERS:
        raise ValueError("Unexpected Figure 2 panel size")
    if not panel.global_prevalence_rank.eq(np.arange(1, N_TASKS + 1)).all():
        raise ValueError("Unexpected Figure 2 task order")
    if len(folds) != N_SAMPLE_ROWS or folds.patient_id.nunique() != N_PATIENTS:
        raise ValueError("Unexpected number of Figure 2 patient rows")
    if folds.duplicated(["task_id", "patient_id"]).any() or set(folds.task_id) != set(panel.task_id):
        raise ValueError("Duplicate or missing patients/tasks in Figure 2 folds")
    if set(folds.y) != {0, 1}:
        raise ValueError("Fold labels must be binary")
    for task in panel.itertuples(index=False):
        group = folds[folds.task_id.eq(task.task_id)]
        if set(group.fold) != set(range(1, N_FOLDS + 1)) or group.groupby("fold").y.nunique().ne(2).any():
            raise ValueError(f"Missing fold or class for {task.task_id}")
        if not (group.cancer.eq(task.cancer) & group.target.eq(task.target)).all():
            raise ValueError(f"Inconsistent fold metadata for {task.task_id}")
        if len(group) != task.n_total or group.y.sum() != task.n_pos or len(group) - group.y.sum() != task.n_neg:
            raise ValueError(f"Wrong class counts for {task.task_id}")
    if folds.groupby("patient_id").cancer.nunique().gt(1).any():
        raise ValueError("A patient occurs in multiple cancer cohorts")
    return panel, folds


def fold_split(rows: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ["patient_id", "y"]
    test = rows.fold.eq(fold)
    return (
        rows.loc[~test, columns].sort_values("patient_id").reset_index(drop=True),
        rows.loc[test, columns].sort_values("patient_id").reset_index(drop=True),
    )


def validate_predictions(predictions: pd.DataFrame, test: pd.DataFrame, description: str) -> None:
    if len(predictions) != len(test) or predictions.patient_id.duplicated().any():
        raise ValueError(f"Wrong prediction count or duplicate patient in {description}")
    observed = predictions.sort_values("patient_id")
    if observed.patient_id.tolist() != test.patient_id.tolist() or observed.y.tolist() != test.y.tolist():
        raise ValueError(f"Wrong held-out patients or labels in {description}")
    p = observed.probability.to_numpy(dtype=float)
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError(f"Invalid probabilities in {description}")


def validate_metrics(metric, predictions: pd.DataFrame, description: str) -> None:
    y = predictions.y.to_numpy()
    p = predictions.probability.to_numpy()
    if (metric.n_test, metric.n_pos_test, metric.n_neg_test) != (len(y), y.sum(), len(y) - y.sum()):
        raise ValueError(f"Wrong held-out counts in {description}")
    if not np.allclose([metric.auc, metric.auprc], [safe_auc(y, p), safe_auprc(y, p)], rtol=0, atol=1e-12):
        raise ValueError(f"AUROC or trapezoidal AUPRC mismatch in {description}")


def code_records() -> dict:
    paths = [
        *ROOT.glob("scripts/*.py"),
        *ROOT.glob("slurm/*.py"),
        *ROOT.glob("slurm/*.sh"),
        *ROOT.glob("config/*.json"),
        ROOT / "requirements.txt",
    ]
    return {relative: record["sha256"] for relative, record in file_records(ROOT, paths).items()}


def run_identity() -> dict:
    content = read_json(RUN_IDENTITY)
    payload = content["payload"]
    if content["signature"] != signature(payload) or payload["code"] != code_records():
        raise ValueError("The run identity or package code has changed since preparation")
    if payload["import_manifest_sha256"] != file_sha256(IMPORT_MANIFEST):
        raise ValueError("The input import manifest has changed since preparation")
    return content


def verify_runtime() -> dict:
    runtime = collect_software_versions(include_torch=True)
    required = read_json(ROOT / "config/runtime_versions.json")
    for name, version in required.items():
        if runtime[name].split("+", 1)[0] != version:
            raise ValueError(f"Required {name} {version}, found {runtime[name]}")
    return {name: runtime[name] for name in required}


def require_gpu(cfg: dict):
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    count = torch.cuda.device_count()
    print(f"CUDA_VISIBLE_DEVICES={visible!r} device_count={count}", flush=True)
    if not visible or count != 1 or not torch.cuda.is_available():
        raise RuntimeError("This worker requires exactly one GPU exposed by Slurm")
    verify_runtime()
    seed_everything(cfg["seed"], cfg["runtime"]["deterministic_algorithms"], require_torch=True)
    print(f"device={torch.cuda.get_device_name(0)} torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
    return torch
