"""Unchanged expression loading, mapping, splitting and normalization."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()



def load_verified_split(
    path: str | Path,
    sample_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    path = Path(path).resolve()
    with open(path, "r") as f:
        split = json.load(f)
    train_idx = np.asarray(split["train_indices"], dtype=np.int64)
    val_idx = np.asarray(split["val_indices"], dtype=np.int64)
    expected_train_ids = [str(x) for x in split["train_sample_ids"]]
    expected_val_ids = [str(x) for x in split["val_sample_ids"]]
    actual_train_ids = [sample_ids[int(i)] for i in train_idx]
    actual_val_ids = [sample_ids[int(i)] for i in val_idx]
    if actual_train_ids != expected_train_ids or actual_val_ids != expected_val_ids:
        raise ValueError(f"Current dataset sample IDs do not match verified split {path}")
    combined = np.concatenate([train_idx, val_idx])
    if len(combined) != len(sample_ids) or not np.array_equal(np.sort(combined), np.arange(len(sample_ids))):
        raise ValueError(f"Verified split {path} is not a complete partition of {len(sample_ids)} samples")
    return train_idx, val_idx, {
        "source_path": str(path),
        "source_sha256": sha256_file(path),
        "sample_ids_verified": True,
    }



def gene_columns_from_header(path: str | Path, meta_columns: list[str]) -> list[str]:
    cols = list(pd.read_csv(path, nrows=0).columns)
    meta = set(meta_columns)
    return [c for c in cols if c not in meta and not str(c).startswith("Unnamed")]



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



def read_expression_dataset(
    dataset_cfg: dict[str, Any],
    gene_order: list[str],
    *,
    max_samples: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    path = dataset_cfg["expression_path"]
    all_cols = list(pd.read_csv(path, nrows=0).columns)
    meta = set(dataset_cfg.get("meta_columns", []))
    sample_col = dataset_cfg.get("sample_id_column")
    raw_gene_cols = [c for c in all_cols if c not in meta and not str(c).startswith("Unnamed")]
    mapping_spec = dataset_cfg.get("expression_column_mapping")
    gene_order_set = set(gene_order)
    if mapping_spec:
        if mapping_spec.get("type") != "ensembl_to_symbol":
            raise ValueError(f"Unsupported expression_column_mapping type: {mapping_spec.get('type')!r}")
        mapping = load_ensembl_to_symbol_map(mapping_spec["gene_symbol_map"])
        renamed_all_gene_cols = uniquify_mapped_names(raw_gene_cols, mapping, dup_suffix=mapping_spec.get("dup_suffix", "__dup"))
        read_gene_cols = [
            raw
            for raw, renamed in zip(raw_gene_cols, renamed_all_gene_cols)
            if renamed in gene_order_set
        ]
        rename_map = dict(zip(raw_gene_cols, renamed_all_gene_cols))
    else:
        read_gene_cols = [c for c in raw_gene_cols if c in gene_order_set]
        rename_map = {}
    read_meta_cols = [c for c in all_cols if c in meta or (sample_col and c == sample_col)]
    usecols = list(dict.fromkeys(read_meta_cols + read_gene_cols))
    df = pd.read_csv(path, usecols=usecols)
    if sample_col and sample_col in df.columns:
        sample_ids = df[sample_col].astype(str).tolist()
    elif "patient_id" in df.columns:
        sample_ids = df["patient_id"].astype(str).tolist()
    else:
        sample_ids = [str(i) for i in range(len(df))]

    gene_cols = [c for c in df.columns if c not in meta and not str(c).startswith("Unnamed")]
    if mapping_spec:
        df = df.rename(columns=rename_map, copy=False)
        gene_cols = [rename_map[c] for c in gene_cols]

    values = df.reindex(columns=gene_order, fill_value=0.0).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    x = values.to_numpy(dtype=np.float32)
    sample_ids = [sid[:12] if sid.startswith("TCGA") else sid for sid in sample_ids]

    if max_samples is not None and max_samples < len(x):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(x), size=int(max_samples), replace=False))
        x = x[idx]
        sample_ids = [sample_ids[int(i)] for i in idx]

    if bool(dataset_cfg.get("apply_log1p", False)):
        if float(np.nanmin(x)) <= -1.0:
            raise ValueError("Cannot apply log1p to expression values <= -1")
        x = np.log1p(x).astype(np.float32)

    preprocessing = {
        "source_path": path,
        "apply_log1p": bool(dataset_cfg.get("apply_log1p", False)),
        "standardize": bool(dataset_cfg.get("standardize", True)),
        "n_samples_loaded": int(len(x)),
        "n_genes": int(len(gene_order)),
        "n_source_gene_columns": int(len(raw_gene_cols)),
        "n_gene_columns_loaded": int(len(read_gene_cols)),
        "missing_gene_count": int(len([g for g in gene_order if g not in set(gene_cols)])),
    }
    return x, sample_ids, preprocessing



def make_train_val_split(n: int, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = max(1, int(round(n * float(val_fraction))))
    n_val = min(n_val, n - 1)
    val = np.sort(idx[:n_val])
    train = np.sort(idx[n_val:])
    return train, val



def standardize_train_val(x: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mean = x[train_idx].mean(axis=0, dtype=np.float64)
    std = x[train_idx].std(axis=0, dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    x_train = ((x[train_idx] - mean) / std).astype(np.float32)
    x_val = ((x[val_idx] - mean) / std).astype(np.float32)
    stats = {
        "mean_summary": {
            "min": float(np.min(mean)),
            "max": float(np.max(mean)),
            "mean": float(np.mean(mean)),
        },
        "std_summary": {
            "min": float(np.min(std)),
            "max": float(np.max(std)),
            "mean": float(np.mean(std)),
        },
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
    }
    return x_train, x_val, stats

