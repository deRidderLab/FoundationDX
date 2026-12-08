#!/usr/bin/env python3
"""Shared deterministic IO and metric helpers for the Figure 2 complete run."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold


TCGA12 = lambda x: str(x).strip()[:12]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH_FIELDS = {
    "bundle",
    "cache_root",
    "checkpoint",
    "checkpoint_dir",
    "common_gene_list",
    "embedding_script",
    "embedding_source",
    "embedding_source_template",
    "gene_embedding_path",
    "gene_info_csv",
    "gene_order_path",
    "graph_path",
    "graph_weights_path",
    "interested_gene_list",
    "model_config",
}


def package_path(value: str | Path) -> Path:
    path = (PACKAGE_ROOT / value).resolve()
    if not path.is_relative_to(PACKAGE_ROOT):
        raise ValueError(f"Runtime path is outside the mutation package: {value}")
    return path


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        cfg = json.load(f)
    cfg["_config_path"] = str(Path(path).resolve())
    for key in ("expression_path", "mutation_path", "output_root"):
        cfg[key] = str(package_path(cfg[key]))
    for model in cfg["models"]:
        for key in MODEL_PATH_FIELDS.intersection(model):
            if model[key] is not None:
                model[key] = str(package_path(model[key]))
        if "expression_column_mapping" in model:
            mapping = model["expression_column_mapping"]
            mapping["gene_symbol_map"] = str(package_path(mapping["gene_symbol_map"]))
    return cfg


def output_root(cfg: dict[str, Any]) -> Path:
    return Path(cfg["output_root"]).resolve()


def ensure_output_dirs(cfg: dict[str, Any]) -> None:
    root = output_root(cfg)
    for name in [
        "tasks",
        "folds",
        "manifest",
        "metrics",
        "embeddings",
        "bilinear",
        "results",
        "plots",
        "logs",
        "config",
    ]:
        (root / name).mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int, deterministic_torch: bool = True, require_torch: bool = False) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        threads = int(os.environ.get("FIG2_TORCH_THREADS", "1"))
        torch.set_num_threads(max(1, threads))
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    except Exception as e:
        if require_torch:
            raise RuntimeError(f"Failed to initialize deterministic torch state: {e!r}") from e


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def file_sha256(path: str | Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: str | Path, include_sha256: bool = True) -> dict[str, Any]:
    path = Path(path)
    rec: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
    }
    if not path.exists():
        return rec
    rec["size_bytes"] = int(path.stat().st_size)
    rec["mtime"] = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    if include_sha256:
        rec["sha256"] = file_sha256(path)
    return rec


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_run_status(root: str | Path, payload: dict[str, Any]) -> None:
    message = dict(payload)
    message["timestamp_utc"] = utc_now_iso()
    logs = Path(root) / "logs"
    write_json(logs / "run_status.json", message)
    status_id = f"{time.time_ns()}_{os.getpid()}.json"
    write_json(logs / "status_events" / status_id, message)


def load_expression_metadata(expression_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(expression_path, usecols=lambda c: c in {"Unnamed: 0", "patient_id", "cancer", "cancer_type"})
    df = df.rename(columns={"Unnamed: 0": "patient_id", "cancer": "cancer_type"})
    if "patient_id" not in df.columns or "cancer_type" not in df.columns:
        raise ValueError("Expression file must contain patient_id/Unnamed: 0 and cancer/cancer_type columns")
    df["patient_id"] = df["patient_id"].map(TCGA12)
    df["cancer_type"] = df["cancer_type"].astype(str).str.strip()
    df = df.drop_duplicates("patient_id", keep="first").sort_values("patient_id").reset_index(drop=True)
    return df


def expression_gene_columns(expression_path: str | Path) -> list[str]:
    cols = list(pd.read_csv(expression_path, nrows=0).columns)
    return [c for c in cols if c not in {"Unnamed: 0", "Unnamed: 0.1", "patient_id", "cancer", "cancer_type"}]


def load_expression_matrix(
    expression_path: str | Path,
    sample_ids: list[str],
    gene_order: list[str],
    fill_missing: float = 0.0,
) -> pd.DataFrame:
    meta = load_expression_frame(expression_path)
    return expression_matrix_from_frame(meta, sample_ids, gene_order, fill_missing=fill_missing)


def load_expression_frame(expression_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(expression_path)
    df = df.rename(columns={"Unnamed: 0": "patient_id", "cancer": "cancer_type"})
    if "patient_id" not in df.columns:
        raise ValueError("Expression file must contain patient_id or Unnamed: 0")
    df["patient_id"] = df["patient_id"].map(TCGA12)
    df = df.drop(columns=["Unnamed: 0.1"], errors="ignore")
    return df.drop_duplicates("patient_id", keep="first").set_index("patient_id")


def expression_matrix_from_frame(
    expr_frame: pd.DataFrame,
    sample_ids: list[str],
    gene_order: list[str],
    fill_missing: float = 0.0,
) -> pd.DataFrame:
    present_samples = [s for s in sample_ids if s in expr_frame.index]
    if len(present_samples) != len(sample_ids):
        missing_samples = sorted(set(sample_ids) - set(present_samples))[:10]
        raise ValueError(f"Missing expression samples: {missing_samples}")

    present_genes = [g for g in gene_order if g in expr_frame.columns]
    missing_genes = [g for g in gene_order if g not in expr_frame.columns]

    if present_genes:
        out = expr_frame.loc[sample_ids, present_genes].apply(pd.to_numeric, errors="coerce")
    else:
        out = pd.DataFrame(index=sample_ids)
    if missing_genes:
        zeros = pd.DataFrame(fill_missing, index=sample_ids, columns=missing_genes, dtype=np.float32)
        out = pd.concat([out, zeros], axis=1)
    out = out.reindex(columns=gene_order).fillna(fill_missing)
    return out.astype(np.float32)


def load_driver_mutations(mutation_path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(mutation_path)
    first = raw.columns[0]
    mut = raw.set_index(first).T
    mut.index = mut.index.map(TCGA12)
    mut.index.name = "patient_id"
    mut.columns = mut.columns.astype(str).str.strip()
    mut = mut.apply(pd.to_numeric, errors="coerce").fillna(0)
    mut = (mut > 0).astype("int8")
    if mut.index.has_duplicates:
        mut = mut.groupby(mut.index).max()
    mut = mut.sort_index()
    return mut


def make_task_id(cancer: str, target: str) -> str:
    safe_target = str(target).replace("/", "_").replace(" ", "_")
    safe_cancer = str(cancer).replace("/", "_").replace(" ", "_")
    return f"{safe_cancer}__{safe_target}"


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return trapezoidal area under the precision-recall curve."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return float(auc(recall, precision))


def make_outer_folds(y: np.ndarray, outer_k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def make_inner_folds(y: np.ndarray, inner_k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def copy_config_snapshot(cfg: dict[str, Any]) -> None:
    root = output_root(cfg)
    snapshot = json.loads(Path(cfg["_config_path"]).read_text())
    snapshot["output_root"] = str(root.relative_to(PACKAGE_ROOT))
    write_json(root / "config" / "run_config.resolved.json", snapshot)


def load_ensembl_to_symbol_map(gene_symbols_path: str | Path) -> dict[str, str]:
    gene_symbols = pd.read_csv(gene_symbols_path)
    required = {"Transcript type", "Gene stable ID", "Gene name"}
    missing = required - set(gene_symbols.columns)
    if missing:
        raise ValueError(f"{gene_symbols_path} is missing columns: {sorted(missing)}")
    protein_coding = (
        gene_symbols[gene_symbols["Transcript type"].eq("protein_coding")]
        .loc[:, ["Gene stable ID", "Gene name"]]
        .dropna()
        .drop_duplicates(subset="Gene stable ID", keep="first")
    )
    return dict(zip(protein_coding["Gene stable ID"].astype(str), protein_coding["Gene name"].astype(str)))


def uniquify_mapped_names(names: list[str], mapping: dict[str, str], dup_suffix: str = "__dup") -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for old in names:
        new = mapping.get(str(old), str(old))
        if new in seen:
            seen[new] += 1
            new = f"{new}{dup_suffix}{seen[new]}"
        else:
            seen[new] = 0
        out.append(new)
    return out


def gene_columns_from_csv(csv_path: str | Path, meta_cols: set[str]) -> list[str]:
    cols = list(pd.read_csv(csv_path, nrows=0).columns)
    return [c for c in cols if c not in meta_cols and not str(c).startswith("Unnamed")]


def derive_gene_order_from_source(source: dict[str, Any], expression_genes: list[str]) -> list[str]:
    source_type = source.get("type")
    if source_type == "expression_genes":
        return list(expression_genes)
    if source_type == "archs4_symbol_columns":
        meta_cols = set(source.get("meta_cols", ["patient_id", "cancer", "barcode", "index", "Unnamed: 0", "Unnamed: 0.1"]))
        raw_cols = gene_columns_from_csv(source["csv_path"], meta_cols)
        mapping = load_ensembl_to_symbol_map(source["gene_symbol_map"])
        return uniquify_mapped_names(raw_cols, mapping, dup_suffix=source.get("dup_suffix", "__dup"))
    if source_type == "text_file":
        with open(source["path"], "r") as f:
            return [line.strip() for line in f if line.strip()]
    raise ValueError(f"Unsupported gene_order_source type: {source_type!r}")


def expression_frame_for_model(expr_frame: pd.DataFrame, model_cfg: dict[str, Any]) -> pd.DataFrame:
    mapping_spec = model_cfg.get("expression_column_mapping")
    if not mapping_spec:
        return expr_frame
    if mapping_spec.get("type") != "ensembl_to_symbol":
        raise ValueError(f"Unsupported expression_column_mapping type: {mapping_spec.get('type')!r}")
    mapping = load_ensembl_to_symbol_map(mapping_spec["gene_symbol_map"])
    meta_cols = set(mapping_spec.get("meta_cols", ["patient_id", "cancer_type", "cancer", "barcode", "index", "Unnamed: 0", "Unnamed: 0.1"]))
    gene_cols = [c for c in expr_frame.columns if c not in meta_cols and not str(c).startswith("Unnamed")]
    renamed_gene_cols = uniquify_mapped_names(gene_cols, mapping, dup_suffix=mapping_spec.get("dup_suffix", "__dup"))
    rename_map = dict(zip(gene_cols, renamed_gene_cols))
    return expr_frame.rename(columns=rename_map, copy=False)


def collect_software_versions(include_torch: bool = False) -> dict[str, str]:
    versions: dict[str, str] = {"python": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}"}
    for pkg in ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib"]:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    if include_torch:
        try:
            import torch

            versions["torch"] = torch.__version__
            versions["cuda_available"] = str(torch.cuda.is_available())
            versions["cuda_version"] = str(torch.version.cuda)
        except Exception as e:
            versions["torch"] = f"unavailable: {e!r}"
    return versions


def save_gene_order(path: str | Path, gene_order: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(map(str, gene_order)) + "\n")
