#!/usr/bin/env python3
"""Train one LeJEPA v8 pretraining run from the ablation matrix."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "ablation_matrix.yaml"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def read_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def write_yaml(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    os.replace(tmp, path)


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ModuleNotFoundError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if torch.cuda.is_available() and hasattr(torch.backends, "cuda"):
            try:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
            except Exception:
                pass


def collect_versions() -> str:
    lines = [f"python={sys.version.split()[0]}"]
    for pkg in ["numpy", "pandas", "pyyaml", "scikit-learn"]:
        try:
            lines.append(f"{pkg}={importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{pkg}=not_installed")
    try:
        import torch

        lines.append(f"torch={torch.__version__}")
        lines.append(f"torch_cuda={torch.version.cuda}")
        lines.append(f"cudnn={torch.backends.cudnn.version()}")
        lines.append(f"cuda_available={torch.cuda.is_available()}")
        lines.append(f"cuda_device_count={torch.cuda.device_count()}")
        lines.append(f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        for index in range(torch.cuda.device_count()):
            lines.append(f"cuda_device_{index}={torch.cuda.get_device_name(index)}")
    except Exception as e:
        lines.append(f"torch=unavailable:{e!r}")
    return "\n".join(lines) + "\n"


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_resume_metrics(
    path: str | Path,
    *,
    resume_epoch: int,
    checkpoint_metric: str,
    checkpoint_best: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(path).resolve()
    frame = pd.read_csv(path)
    if "epoch" not in frame or checkpoint_metric not in frame:
        raise ValueError(f"Resume metrics {path} must contain epoch and {checkpoint_metric}")
    frame = frame[frame["epoch"].astype(int) <= int(resume_epoch)].copy()
    if frame.empty or int(frame.iloc[-1]["epoch"]) != int(resume_epoch):
        raise ValueError(f"Resume metrics {path} do not contain resume epoch {resume_epoch}")
    epochs = frame["epoch"].astype(int).tolist()
    if epochs != list(range(epochs[0], int(resume_epoch) + 1)):
        raise ValueError(f"Resume metrics {path} are not contiguous through epoch {resume_epoch}")
    best_idx = frame[checkpoint_metric].astype(float).idxmin()
    best_row = frame.loc[best_idx].to_dict()
    if int(best_row["epoch"]) != int(resume_epoch):
        raise ValueError(
            f"Resume checkpoint epoch {resume_epoch} is not the best historical {checkpoint_metric}; "
            f"best is epoch {int(best_row['epoch'])}"
        )
    if not np.isclose(float(best_row[checkpoint_metric]), float(checkpoint_best), rtol=0.0, atol=1e-8):
        raise ValueError(
            f"Resume checkpoint best {checkpoint_best} does not match metrics "
            f"{float(best_row[checkpoint_metric])}"
        )
    return frame.to_dict(orient="records"), best_row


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


def mapped_gene_columns(dataset_cfg: dict[str, Any]) -> list[str]:
    cols = gene_columns_from_header(dataset_cfg["expression_path"], dataset_cfg.get("meta_columns", []))
    mapping_spec = dataset_cfg.get("expression_column_mapping")
    if not mapping_spec:
        return cols
    if mapping_spec.get("type") != "ensembl_to_symbol":
        raise ValueError(f"Unsupported expression_column_mapping type: {mapping_spec.get('type')!r}")
    mapping = load_ensembl_to_symbol_map(mapping_spec["gene_symbol_map"])
    return uniquify_mapped_names(cols, mapping, dup_suffix=mapping_spec.get("dup_suffix", "__dup"))


def resolve_gene_order(cfg: dict[str, Any]) -> list[str]:
    spec = cfg.get("gene_order", {})
    if spec.get("path"):
        with open(spec["path"], "r") as f:
            genes = [line.strip() for line in f if line.strip()]
    else:
        source = str(spec.get("source", "tcga_expression"))
        tcga_genes = mapped_gene_columns(cfg["datasets"]["tcga"])
        if source == "tcga_expression":
            genes = tcga_genes
        elif source == "tcga_archs4_symbol_intersection":
            if "archs4_cancer" not in cfg.get("datasets", {}):
                raise ValueError("gene_order.source tcga_archs4_symbol_intersection requires datasets.archs4_cancer")
            archs4_genes = mapped_gene_columns(cfg["datasets"]["archs4_cancer"])
            archs4_set = set(archs4_genes)
            genes = [g for g in tcga_genes if g in archs4_set]
        else:
            raise ValueError(f"Unsupported gene_order.source: {source!r}")
    max_genes = spec.get("max_genes")
    if max_genes is not None:
        genes = genes[: int(max_genes)]
    if not genes:
        raise ValueError("Resolved gene order is empty")
    return genes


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


def read_gmt_modules(
    path: str | Path,
    gene_to_idx: dict[str, int],
    *,
    min_overlap: int,
    max_overlap: int,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    modules = []
    raw_modules = 0
    dropped_small = 0
    dropped_large = 0
    dropped_empty = 0
    with open(path, "r") as f:
        for line in f:
            raw_modules += 1
            fields = line.rstrip("\n").split("\t")
            genes = sorted({gene_to_idx[g] for g in fields[2:] if g in gene_to_idx})
            if not genes:
                dropped_empty += 1
                continue
            if len(genes) < min_overlap:
                dropped_small += 1
                continue
            if len(genes) > max_overlap:
                dropped_large += 1
                continue
            modules.append(np.asarray(genes, dtype=np.int64))
    stats = {
        "path": str(path),
        "raw_modules": int(raw_modules),
        "kept_modules": int(len(modules)),
        "dropped_empty": int(dropped_empty),
        "dropped_below_min_overlap": int(dropped_small),
        "dropped_above_max_overlap": int(dropped_large),
        "min_overlap": int(min_overlap),
        "max_overlap": int(max_overlap),
    }
    return modules, stats


def resolve_pathway_gmt(mask_cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve a Reactome GMT path for LeJEPA v8 pathway masks, downloading only if needed."""

    local_candidates = [p for p in mask_cfg.get("local_gmt_candidates", []) if p]
    for candidate in local_candidates:
        path = Path(candidate)
        if path.exists() and path.stat().st_size > 0:
            return {"path": str(path.resolve()), "source": "local", "source_detail": str(path)}

    output_path = Path(mask_cfg.get("download_path", "lejepa_v8/resources/pathways/reactome_pathways.gmt")).resolve()
    if output_path.exists() and output_path.stat().st_size > 0:
        return {"path": str(output_path), "source": "cached_download", "source_detail": str(output_path)}

    urls = list(mask_cfg.get("reactome_download_urls", [])) + list(mask_cfg.get("fallback_download_urls", []))
    errors = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        tmp = output_path.with_name(f".{output_path.name}.{os.getpid()}.download")
        try:
            urllib.request.urlretrieve(url, tmp)
            if str(url).endswith(".zip"):
                with zipfile.ZipFile(tmp) as zf:
                    members = [m for m in zf.namelist() if m.endswith(".gmt")]
                    if not members:
                        raise ValueError(f"Downloaded zip from {url} contains no GMT file")
                    with zf.open(members[0]) as src, open(output_path, "wb") as dst:
                        dst.write(src.read())
                tmp.unlink(missing_ok=True)
            else:
                os.replace(tmp, output_path)
            if output_path.exists() and output_path.stat().st_size > 0:
                return {"path": str(output_path), "source": "download", "source_detail": url}
        except Exception as e:
            errors.append({"url": url, "error": repr(e)})
            tmp.unlink(missing_ok=True)
    raise FileNotFoundError(
        "No valid Reactome GMT could be resolved for LeJEPA v8 pathway-aware masks. "
        f"Checked local candidates {local_candidates} and download URLs {[u for u in urls]}; errors={errors}"
    )


def coexpr_anchor_modules(
    x_train: np.ndarray,
    n_modules: int,
    max_samples: int,
    seed: int,
    top_k: int | None = None,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    if len(x_train) > max_samples:
        sample_idx = rng.choice(len(x_train), size=int(max_samples), replace=False)
        x = x_train[sample_idx]
    else:
        x = x_train
    n_genes = x.shape[1]
    n_modules = min(int(n_modules), n_genes)
    anchors = np.sort(rng.choice(n_genes, size=n_modules, replace=False))
    z = x.astype(np.float32)
    z = z - z.mean(axis=0, keepdims=True)
    denom = z.std(axis=0, keepdims=True)
    denom = np.where(denom < 1e-6, 1.0, denom)
    z = z / denom
    scores = np.abs(z.T @ z[:, anchors]) / max(1, z.shape[0] - 1)
    modules = []
    if top_k is not None and int(top_k) > 0:
        k = min(int(top_k), n_genes)
        for module_idx in range(n_modules):
            genes = np.argpartition(-scores[:, module_idx], kth=k - 1)[:k]
            modules.append(np.sort(genes).astype(np.int64))
    else:
        assignment = scores.argmax(axis=1)
        for module_idx in range(n_modules):
            genes = np.where(assignment == module_idx)[0]
            if len(genes):
                modules.append(genes.astype(np.int64))
    return modules


PATHWAY_MASK_STRATEGIES = {"pathway_mix", "pathway_mix_balanced", "pathway_curriculum", "reactome_coexpr_mix"}
COEXPR_MASK_STRATEGIES = {"coexpr", "reactome_coexpr_mix"}


def uses_pathway_modules(variant_cfg: dict[str, Any]) -> bool:
    return str(variant_cfg.get("mask_strategy", "random")) in PATHWAY_MASK_STRATEGIES


def uses_coexpression_modules(variant_cfg: dict[str, Any]) -> bool:
    return str(variant_cfg.get("mask_strategy", "random")) in COEXPR_MASK_STRATEGIES


def normalize_source_mixture(raw: dict[str, Any] | None) -> dict[str, float]:
    base = {"random": 0.4, "pathway": 0.3, "coexpression": 0.3}
    if raw:
        base.update({str(k): float(v) for k, v in raw.items()})
    for key, value in base.items():
        if value < 0:
            raise ValueError(f"source_mixture.{key} must be non-negative, got {value}")
    total = float(sum(base.values()))
    if total <= 0:
        raise ValueError("source_mixture must have positive total weight")
    return {key: float(value / total) for key, value in base.items()}


def module_size_summary(modules: list[np.ndarray]) -> dict[str, Any]:
    if not modules:
        return {"n_modules": 0, "min_size": None, "median_size": None, "max_size": None}
    sizes = np.asarray([len(m) for m in modules], dtype=np.int64)
    return {
        "n_modules": int(len(modules)),
        "min_size": int(sizes.min()),
        "median_size": float(np.median(sizes)),
        "max_size": int(sizes.max()),
    }


class MaskSampler:
    def __init__(
        self,
        n_genes: int,
        cfg: dict[str, Any],
        variant_cfg: dict[str, Any],
        *,
        seed: int,
        gene_order: list[str],
        x_train: np.ndarray | None = None,
    ):
        self.n_genes = int(n_genes)
        self.cfg = cfg
        self.variant_cfg = variant_cfg
        self.rng = np.random.default_rng(seed)
        self.step = 0
        self.context_counts = np.zeros(n_genes, dtype=np.int64)
        self.target_counts = np.zeros(n_genes, dtype=np.int64)
        self.source_sample_counts: dict[str, int] = {
            "coverage_warmup": 0,
            "random": 0,
            "pathway": 0,
            "coexpression": 0,
        }
        self.source_target_counts: dict[str, int] = {
            "coverage_warmup": 0,
            "random": 0,
            "pathway": 0,
            "coexpression": 0,
        }
        self.strategy = variant_cfg.get("mask_strategy", "random")
        self.current_epoch = 0
        context_fraction = float(variant_cfg.get("context_fraction", cfg["context_fraction"]))
        target_fraction = float(variant_cfg.get("target_fraction", cfg["target_fraction"]))
        self.n_context = max(int(cfg.get("min_context_genes", 1)), int(round(n_genes * context_fraction)))
        target_genes = variant_cfg.get("target_genes")
        if target_genes is None:
            module_strategy = self.strategy in PATHWAY_MASK_STRATEGIES or self.strategy in COEXPR_MASK_STRATEGIES
            target_genes = cfg.get("pathway_target_genes" if module_strategy else "target_genes")
        if target_genes is None:
            self.n_target = max(int(cfg.get("min_target_genes", 1)), int(round(n_genes * target_fraction)))
        else:
            self.n_target = max(int(cfg.get("min_target_genes", 1)), int(target_genes))
        self.n_context = min(self.n_context, n_genes - 1)
        self.n_target = min(self.n_target, n_genes - 1)
        if self.n_context + self.n_target > n_genes:
            self.n_context = n_genes - self.n_target
        self.n_target_views = 1
        if self.strategy == "multiview":
            self.n_target_views = int(variant_cfg.get("target_views", cfg.get("target_views", 8)))
        self.pathway_random_fraction = float(
            variant_cfg.get("pathway_random_fraction", cfg.get("pathway_random_fraction", 0.25))
        )
        self.pathway_halo_fraction = float(
            variant_cfg.get("pathway_halo_fraction", cfg.get("pathway_halo_fraction", 0.25))
        )
        self.balanced_underexposed_fraction = float(
            variant_cfg.get("balanced_underexposed_fraction", cfg.get("balanced_underexposed_fraction", 0.25))
        )
        self.balanced_replacement_fraction = float(
            variant_cfg.get("balanced_replacement_fraction", cfg.get("balanced_replacement_fraction", 0.25))
        )
        self.curriculum_random_epochs = int(
            variant_cfg.get("curriculum_random_epochs", cfg.get("curriculum_random_epochs", 20))
        )
        self.curriculum_ramp_epochs = int(
            variant_cfg.get("curriculum_ramp_epochs", cfg.get("curriculum_ramp_epochs", 80))
        )
        self.curriculum_final_pathway_fraction = float(
            variant_cfg.get("curriculum_final_pathway_fraction", cfg.get("curriculum_final_pathway_fraction", 0.5))
        )
        self.source_mixture = normalize_source_mixture(variant_cfg.get("source_mixture", cfg.get("source_mixture")))
        if not 0.0 <= self.pathway_random_fraction <= 1.0:
            raise ValueError(f"pathway_random_fraction must be in [0, 1], got {self.pathway_random_fraction}")
        if not 0.0 <= self.pathway_halo_fraction < 1.0:
            raise ValueError(f"pathway_halo_fraction must be in [0, 1), got {self.pathway_halo_fraction}")
        if not 0.0 <= self.balanced_underexposed_fraction <= 1.0:
            raise ValueError(
                f"balanced_underexposed_fraction must be in [0, 1], got {self.balanced_underexposed_fraction}"
            )
        if not 0.0 <= self.balanced_replacement_fraction <= 1.0:
            raise ValueError(
                f"balanced_replacement_fraction must be in [0, 1], got {self.balanced_replacement_fraction}"
            )
        if not 0.0 <= self.curriculum_final_pathway_fraction <= 1.0:
            raise ValueError(
                f"curriculum_final_pathway_fraction must be in [0, 1], got {self.curriculum_final_pathway_fraction}"
            )
        self.pathway_modules: list[np.ndarray] = []
        self.coexpr_modules: list[np.ndarray] = []
        self.modules: list[np.ndarray] = []
        self.module_source = "none"
        self.module_filter_stats: dict[str, Any] | None = None
        self.coexpression_module_stats: dict[str, Any] | None = None
        self.pathway_composition = {
            "module_targets": 0,
            "random_targets": 0,
            "selected_module_size_total": 0,
            "module_gene_total": 0,
            "random_halo_gene_total": 0,
            "min_module_genes_per_module_target": None,
            "max_module_genes_per_module_target": 0,
        }
        if self.strategy in PATHWAY_MASK_STRATEGIES:
            gmt_path = cfg.get("pathway_gmt")
            if not gmt_path:
                raise ValueError(f"{self.strategy} mask strategy requires masks.pathway_gmt after preflight")
            self.pathway_modules, self.module_filter_stats = read_gmt_modules(
                gmt_path,
                {g: i for i, g in enumerate(gene_order)},
                min_overlap=int(cfg.get("pathway_min_overlap", 8)),
                max_overlap=int(cfg.get("pathway_max_overlap", 512)),
            )
            self.module_source = str(gmt_path)
            if not self.pathway_modules:
                raise ValueError(
                    f"{self.strategy} resolved no usable Reactome modules after overlap filtering; "
                    "LeJEPA v8 forbids contiguous gene-order fallback"
                )
        if self.strategy in COEXPR_MASK_STRATEGIES:
            if x_train is None:
                raise ValueError(f"{self.strategy} mask strategy requires x_train from the training split")
            self.coexpr_modules = coexpr_anchor_modules(
                x_train,
                int(cfg.get("coexpr_n_modules", 256)),
                int(cfg.get("coexpr_max_samples", 4096)),
                seed,
                cfg.get("coexpr_top_k"),
            )
            if not self.coexpr_modules:
                raise ValueError(f"{self.strategy} resolved no train-split coexpression modules")
            self.coexpression_module_stats = {
                **module_size_summary(self.coexpr_modules),
                "source": "train_data_anchor_coexpression",
                "train_samples": int(x_train.shape[0]),
                "max_samples": int(cfg.get("coexpr_max_samples", 4096)),
                "requested_modules": int(cfg.get("coexpr_n_modules", 256)),
                "top_k": None if cfg.get("coexpr_top_k") is None else int(cfg.get("coexpr_top_k")),
            }
            if self.strategy == "coexpr":
                self.module_source = "train_data_anchor_coexpression"
        if self.strategy in PATHWAY_MASK_STRATEGIES:
            self.modules = self.pathway_modules
        elif self.strategy == "coexpr":
            self.modules = self.coexpr_modules
        elif self.strategy not in {"random", "multiview"}:
            raise ValueError(f"Unsupported LeJEPA v8 mask_strategy: {self.strategy!r}")

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def _coverage_mask(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        chunks = max(2, int(np.ceil(self.n_genes / max(1, self.n_target))))
        ctx = np.zeros((batch_size, self.n_context), dtype=np.int64)
        tgt = np.zeros((batch_size, self.n_target), dtype=np.int64)
        all_genes = np.arange(self.n_genes, dtype=np.int64)
        for b in range(batch_size):
            offset = (self.step * batch_size + b) % chunks
            start = int(round(offset * self.n_genes / chunks))
            end = int(round((offset + 1) * self.n_genes / chunks))
            target = all_genes[start:end]
            if len(target) < self.n_target:
                pool = np.setdiff1d(all_genes, target, assume_unique=True)
                fill = self.rng.choice(pool, size=self.n_target - len(target), replace=False)
                target = np.concatenate([target, fill])
            elif len(target) > self.n_target:
                target = self.rng.choice(target, size=self.n_target, replace=False)
            context_pool = np.setdiff1d(all_genes, target, assume_unique=True)
            context = self.rng.choice(context_pool, size=self.n_context, replace=False)
            ctx[b] = np.sort(context)
            tgt[b] = np.sort(target)
        return ctx, tgt

    def _record_pathway_module_target(self, selected_module_size: int, module_genes: int, random_halo_genes: int) -> None:
        comp = self.pathway_composition
        comp["module_targets"] += 1
        comp["selected_module_size_total"] += int(selected_module_size)
        comp["module_gene_total"] += int(module_genes)
        comp["random_halo_gene_total"] += int(random_halo_genes)
        current_min = comp["min_module_genes_per_module_target"]
        if current_min is None or module_genes < current_min:
            comp["min_module_genes_per_module_target"] = int(module_genes)
        comp["max_module_genes_per_module_target"] = max(
            int(comp["max_module_genes_per_module_target"]),
            int(module_genes),
        )

    def _record_pathway_random_target(self) -> None:
        self.pathway_composition["random_targets"] += 1

    def _record_source_target(self, source: str, target: np.ndarray) -> None:
        if source not in self.source_sample_counts:
            self.source_sample_counts[source] = 0
            self.source_target_counts[source] = 0
        self.source_sample_counts[source] += 1
        self.source_target_counts[source] += int(len(target))

    def _select_module(self, modules: list[np.ndarray], *, balanced: bool = False) -> np.ndarray:
        if not modules:
            raise ValueError(f"{self.strategy} requested module sampling but no modules are available")
        if not balanced:
            return modules[int(self.rng.integers(0, len(modules)))]
        means = np.asarray([float(self.target_counts[module].mean()) for module in modules], dtype=np.float64)
        weights = 1.0 / (1.0 + means)
        weights = weights / weights.sum()
        return modules[int(self.rng.choice(len(modules), p=weights))]

    def _module_target(
        self,
        modules: list[np.ndarray],
        *,
        source: str,
        halo_fraction: float | None = None,
        record: bool = False,
        balanced: bool = False,
    ) -> np.ndarray:
        module = self._select_module(modules, balanced=balanced)
        target = np.asarray(module, dtype=np.int64)
        if halo_fraction is not None:
            target_size = int(self.n_target)
            max_halo = int(round(target_size * float(halo_fraction)))
            if target_size > 1:
                max_halo = min(max_halo, target_size - 1)
            else:
                max_halo = 0
            desired_module_genes = target_size - max_halo
            n_module = min(len(target), desired_module_genes)
            if len(target) > n_module:
                module_part = self.rng.choice(target, size=n_module, replace=False)
            else:
                module_part = target
            fill_count = target_size - len(module_part)
            if fill_count > 0:
                all_genes = np.arange(self.n_genes, dtype=np.int64)
                pool = np.setdiff1d(all_genes, target, assume_unique=False)
                if len(pool) < fill_count:
                    pool = np.setdiff1d(all_genes, module_part, assume_unique=False)
                fill = self.rng.choice(pool, size=fill_count, replace=False)
                out = np.concatenate([module_part, fill])
            else:
                out = module_part
            if record and source == "pathway":
                self._record_pathway_module_target(
                    selected_module_size=len(target),
                    module_genes=len(module_part),
                    random_halo_genes=fill_count,
                )
            return np.sort(out)
        if len(target) >= self.n_target:
            return np.sort(self.rng.choice(target, size=self.n_target, replace=False))
        pool = np.setdiff1d(np.arange(self.n_genes, dtype=np.int64), target, assume_unique=False)
        fill = self.rng.choice(pool, size=self.n_target - len(target), replace=False)
        return np.sort(np.concatenate([target, fill]))

    def _random_target(self, *, balanced: bool = False) -> np.ndarray:
        all_genes = np.arange(self.n_genes, dtype=np.int64)
        if not balanced:
            return np.sort(self.rng.choice(all_genes, size=self.n_target, replace=False))
        q = float(np.quantile(self.target_counts, self.balanced_underexposed_fraction))
        pool = np.where(self.target_counts <= q)[0].astype(np.int64)
        if len(pool) < self.n_target:
            pool = all_genes
        return np.sort(self.rng.choice(pool, size=self.n_target, replace=False))

    def _balance_target(self, target: np.ndarray) -> np.ndarray:
        n_replace = int(round(self.n_target * self.balanced_replacement_fraction))
        if n_replace <= 0:
            return np.sort(target)
        q = float(np.quantile(self.target_counts, self.balanced_underexposed_fraction))
        underexposed = np.where(self.target_counts <= q)[0].astype(np.int64)
        candidates = np.setdiff1d(underexposed, target, assume_unique=False)
        if len(candidates) == 0:
            return np.sort(target)
        n_replace = min(n_replace, len(candidates), len(target))
        add = self.rng.choice(candidates, size=n_replace, replace=False)
        drop = self.rng.choice(target, size=n_replace, replace=False)
        out = np.setdiff1d(target, drop, assume_unique=False)
        out = np.unique(np.concatenate([out, add])).astype(np.int64)
        if len(out) < self.n_target:
            fill_pool = np.setdiff1d(np.arange(self.n_genes, dtype=np.int64), out, assume_unique=False)
            fill = self.rng.choice(fill_pool, size=self.n_target - len(out), replace=False)
            out = np.concatenate([out, fill])
        elif len(out) > self.n_target:
            out = self.rng.choice(out, size=self.n_target, replace=False)
        return np.sort(out)

    def _curriculum_pathway_fraction(self) -> float:
        if self.current_epoch <= self.curriculum_random_epochs:
            return 0.0
        ramp_epochs = max(1, self.curriculum_ramp_epochs)
        progress = min(1.0, max(0.0, (self.current_epoch - self.curriculum_random_epochs) / ramp_epochs))
        return float(progress * self.curriculum_final_pathway_fraction)

    def _sample_source(self) -> str:
        if self.strategy == "coexpr":
            return "coexpression"
        if self.strategy == "pathway_curriculum":
            return "pathway" if self.rng.random() < self._curriculum_pathway_fraction() else "random"
        if self.strategy in {"pathway_mix", "pathway_mix_balanced"}:
            return "random" if self.rng.random() < self.pathway_random_fraction else "pathway"
        if self.strategy == "reactome_coexpr_mix":
            labels = list(self.source_mixture)
            probs = np.asarray([self.source_mixture[label] for label in labels], dtype=np.float64)
            return str(self.rng.choice(labels, p=probs))
        return "random"

    def _target_for_source(self, source: str, *, update_counts: bool) -> np.ndarray:
        balanced = self.strategy == "pathway_mix_balanced"
        if source == "random":
            target = self._random_target(balanced=balanced)
            if update_counts and self.strategy in PATHWAY_MASK_STRATEGIES:
                self._record_pathway_random_target()
        elif source == "pathway":
            target = self._module_target(
                self.pathway_modules,
                source="pathway",
                halo_fraction=self.pathway_halo_fraction,
                record=update_counts,
                balanced=balanced,
            )
            if balanced:
                target = self._balance_target(target)
        elif source == "coexpression":
            target = self._module_target(
                self.coexpr_modules,
                source="coexpression",
                halo_fraction=None,
                record=False,
                balanced=False,
            )
        else:
            raise ValueError(f"Unsupported target source: {source!r}")
        return np.sort(target)

    def sample(self, batch_size: int, *, update_counts: bool = True) -> tuple[np.ndarray, np.ndarray]:
        warmup = int(self.cfg.get("coverage_warmup_batches", 0))
        if self.step < warmup:
            ctx, tgt = self._coverage_mask(batch_size)
            if update_counts:
                flat_tgt = tgt.reshape(-1, tgt.shape[-1]) if tgt.ndim == 3 else tgt
                for target in flat_tgt:
                    self._record_source_target("coverage_warmup", target)
        else:
            ctx = np.zeros((batch_size, self.n_context), dtype=np.int64)
            if self.n_target_views > 1:
                tgt = np.zeros((self.n_target_views, batch_size, self.n_target), dtype=np.int64)
            else:
                tgt = np.zeros((batch_size, self.n_target), dtype=np.int64)
            all_genes = np.arange(self.n_genes, dtype=np.int64)
            for b in range(batch_size):
                if self.strategy == "multiview":
                    context = self.rng.choice(all_genes, size=self.n_context, replace=False)
                    ctx[b] = np.sort(context)
                    views = []
                    for _ in range(self.n_target_views):
                        target = self.rng.choice(all_genes, size=self.n_target, replace=False)
                        views.append(np.sort(target))
                    for view_idx, target in enumerate(views):
                        tgt[view_idx, b] = target
                    if update_counts:
                        for target in views:
                            self._record_source_target("random", target)
                    continue
                source = self._sample_source()
                target = self._target_for_source(source, update_counts=update_counts)
                context_pool = np.setdiff1d(all_genes, target, assume_unique=False)
                context = self.rng.choice(context_pool, size=self.n_context, replace=False)
                ctx[b] = np.sort(context)
                tgt[b] = target
                if update_counts:
                    self._record_source_target(source, target)
        if update_counts:
            np.add.at(self.context_counts, ctx.ravel(), 1)
            np.add.at(self.target_counts, tgt.ravel(), 1)
            self.step += 1
        return ctx, tgt

    def _pathway_composition_stats(self) -> dict[str, Any]:
        comp = dict(self.pathway_composition)
        module_targets = max(1, int(comp["module_targets"]))
        module_total = int(comp["module_gene_total"])
        halo_total = int(comp["random_halo_gene_total"])
        comp["mean_selected_module_size"] = float(comp["selected_module_size_total"] / module_targets)
        comp["mean_module_genes_per_module_target"] = float(module_total / module_targets)
        comp["mean_random_halo_genes_per_module_target"] = float(halo_total / module_targets)
        denom = module_total + halo_total
        comp["mean_module_share_per_module_target"] = float(module_total / denom) if denom else None
        return comp

    def _source_proportions(self) -> dict[str, float]:
        total = float(sum(self.source_target_counts.values()))
        if total <= 0:
            return {key: 0.0 for key in self.source_target_counts}
        return {key: float(value / total) for key, value in self.source_target_counts.items()}

    def _underexposed_genes(self, gene_order: list[str]) -> tuple[float, list[str]]:
        median_target = float(np.median(self.target_counts))
        if median_target <= 0:
            idx = np.where(self.target_counts == 0)[0]
            return 0.0, [gene_order[i] for i in idx]
        threshold = 0.5 * median_target
        idx = np.where(self.target_counts < threshold)[0]
        return float(threshold), [gene_order[i] for i in idx]

    def _top_exposed_genes(self, gene_order: list[str], counts: np.ndarray, n: int = 25) -> list[dict[str, Any]]:
        if len(counts) == 0:
            return []
        order = np.argsort(-counts, kind="stable")[: int(n)]
        return [
            {
                "rank": int(rank + 1),
                "gene": gene_order[int(i)],
                "count": int(counts[int(i)]),
            }
            for rank, i in enumerate(order)
        ]

    def stats(self, gene_order: list[str]) -> dict[str, Any]:
        source_proportions = self._source_proportions()
        underexposed_threshold, underexposed_genes = self._underexposed_genes(gene_order)
        return {
            "strategy": self.strategy,
            "module_source": self.module_source,
            "module_filter_stats": self.module_filter_stats,
            "coexpression_module_stats": self.coexpression_module_stats,
            "n_modules": int(len(self.modules)),
            "n_pathway_modules": int(len(self.pathway_modules)),
            "n_coexpression_modules": int(len(self.coexpr_modules)),
            "n_target_views": int(self.n_target_views),
            "pathway_random_fraction": float(self.pathway_random_fraction),
            "pathway_halo_fraction": float(self.pathway_halo_fraction),
            "source_mixture": self.source_mixture,
            "source_sample_counts": {k: int(v) for k, v in self.source_sample_counts.items()},
            "target_source_counts": {k: int(v) for k, v in self.source_target_counts.items()},
            "target_source_proportions": source_proportions,
            "random_target_proportion": float(source_proportions.get("random", 0.0)),
            "pathway_target_proportion": float(source_proportions.get("pathway", 0.0)),
            "coexpression_target_proportion": float(source_proportions.get("coexpression", 0.0)),
            "pathway_composition": self._pathway_composition_stats() if self.strategy in PATHWAY_MASK_STRATEGIES else None,
            "curriculum": {
                "current_epoch": int(self.current_epoch),
                "random_epochs": int(self.curriculum_random_epochs),
                "ramp_epochs": int(self.curriculum_ramp_epochs),
                "final_pathway_fraction": float(self.curriculum_final_pathway_fraction),
                "current_pathway_fraction": float(self._curriculum_pathway_fraction())
                if self.strategy == "pathway_curriculum"
                else None,
            },
            "n_context_per_sample": int(self.n_context),
            "n_target_per_sample": int(self.n_target),
            "min_context_count": int(self.context_counts.min()),
            "min_target_count": int(self.target_counts.min()),
            "median_context_count": float(np.median(self.context_counts)),
            "median_target_count": float(np.median(self.target_counts)),
            "max_context_count": int(self.context_counts.max()),
            "max_target_count": int(self.target_counts.max()),
            "top_overexposed_context_genes": self._top_exposed_genes(gene_order, self.context_counts),
            "top_overexposed_target_genes": self._top_exposed_genes(gene_order, self.target_counts),
            "top_overexposed_genes": self._top_exposed_genes(gene_order, self.target_counts),
            "underexposed_target_threshold": float(underexposed_threshold),
            "underexposed_genes": underexposed_genes,
            "zero_context_genes": [gene_order[i] for i in np.where(self.context_counts == 0)[0]],
            "zero_target_genes": [gene_order[i] for i in np.where(self.target_counts == 0)[0]],
            "per_gene": [
                {
                    "gene": gene,
                    "context_count": int(self.context_counts[i]),
                    "target_count": int(self.target_counts[i]),
                }
                for i, gene in enumerate(gene_order)
            ],
        }


def make_predictor(d_model: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Linear(d_model, 2 * d_model),
        nn.GELU(),
        nn.Linear(2 * d_model, d_model),
    )


class TargetTokenPredictor:
    @staticmethod
    def build(d_model: int, *, mode: str = "pooled", n_heads: int = 4, dropout: float = 0.1):
        import torch
        import torch.nn as nn

        if mode == "pooled":

            class _Predictor(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.LayerNorm(2 * d_model),
                        nn.Linear(2 * d_model, 2 * d_model),
                        nn.GELU(),
                        nn.Linear(2 * d_model, d_model),
                    )

                def forward(self, context_pooled, target_gene_emb, context_tokens=None):
                    b, t, d = target_gene_emb.shape
                    ctx = context_pooled.unsqueeze(1).expand(b, t, d)
                    return self.net(torch.cat([ctx, target_gene_emb], dim=-1))

            return _Predictor()

        if mode == "cross_attention":

            class _CrossAttentionPredictor(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.query_ln = nn.LayerNorm(d_model)
                    self.context_ln = nn.LayerNorm(d_model)
                    self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
                    self.dropout = nn.Dropout(dropout)
                    self.ln = nn.LayerNorm(d_model)
                    self.ff = nn.Sequential(
                        nn.Linear(d_model, 2 * d_model),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(2 * d_model, d_model),
                    )

                def forward(self, context_pooled, target_gene_emb, context_tokens=None):
                    if context_tokens is None:
                        context_tokens = context_pooled.unsqueeze(1)
                    attended, _ = self.attn(
                        self.query_ln(target_gene_emb),
                        self.context_ln(context_tokens),
                        self.context_ln(context_tokens),
                        need_weights=False,
                    )
                    h = self.ln(target_gene_emb + self.dropout(attended))
                    return h + self.dropout(self.ff(h))

            return _CrossAttentionPredictor()

        raise ValueError(f"Unsupported token predictor mode: {mode!r}")


def _sigreg_all_reduce_mean(x):
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return x
    try:
        from torch.distributed.nn import ReduceOp
        from torch.distributed.nn import all_reduce as functional_all_reduce

        return functional_all_reduce(x, ReduceOp.AVG)
    except Exception:
        y = x.clone()
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        return y / dist.get_world_size()


def _sigreg_world_size() -> int:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return int(dist.get_world_size())
    return 1


def sigreg_weight(loss_cfg: dict[str, Any]) -> float:
    return float(loss_cfg.get("sigreg_weight", loss_cfg.get("sigreg_variance_weight", 0.05)))


def sigreg_loss(z, loss_cfg: dict[str, Any]):
    import torch

    if z.ndim < 2:
        raise ValueError(f"SIGReg expects at least 2 dimensions, got shape={tuple(z.shape)}")
    if z.ndim != 2:
        z = z.reshape(-1, z.shape[-1])
    n_samples = int(z.shape[-2])
    if n_samples == 0:
        return z.sum() * 0.0

    t_max = float(loss_cfg.get("sigreg_t_max", 3.0))
    n_points = int(loss_cfg.get("sigreg_n_points", 17))
    num_slices = int(loss_cfg.get("sigreg_num_slices", 256))
    if n_points < 3 or n_points % 2 != 1:
        raise ValueError(f"sigreg_n_points must be an odd integer >= 3, got {n_points}")
    if num_slices < 1:
        raise ValueError(f"sigreg_num_slices must be >= 1, got {num_slices}")

    math_dtype = torch.float32 if z.dtype in (torch.float16, torch.bfloat16) else z.dtype
    z = z.to(math_dtype)
    t = torch.linspace(0.0, t_max, n_points, device=z.device, dtype=math_dtype)
    dt = t_max / float(n_points - 1)
    weights = torch.full((n_points,), 2.0 * dt, device=z.device, dtype=math_dtype)
    weights[[0, -1]] = dt
    phi = torch.exp(-0.5 * t.square())
    weights = weights * phi

    directions = torch.randn((z.shape[-1], num_slices), device=z.device, dtype=math_dtype)
    directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-12)
    projected = z @ directions
    x_t = projected.unsqueeze(-1) * t
    cos_mean = _sigreg_all_reduce_mean(torch.cos(x_t).mean(dim=-3))
    sin_mean = _sigreg_all_reduce_mean(torch.sin(x_t).mean(dim=-3))
    err = (cos_mean - phi).square() + sin_mean.square()
    stats = (err @ weights) * n_samples * _sigreg_world_size()
    clip_value = loss_cfg.get("sigreg_clip_value")
    if clip_value is not None:
        stats = torch.where(stats < float(clip_value), torch.zeros_like(stats), stats)
    return stats.mean()


def unwrap_module(module):
    return module.module if hasattr(module, "module") else module


def encode_pooled(model, x_batch, gene_idx, encoder: str | None = None):
    # Positional selectors are scattered with the tensors, including short batches.
    return model(x_batch, gene_idx, "pooled", encoder)


def encode_tokens(model, x_batch, gene_idx, encoder: str | None = None):
    return model(x_batch, gene_idx, "tokens", encoder)


def augment_context(x, aug_cfg: dict[str, Any]):
    import torch

    y = x
    noise_std = float(aug_cfg.get("noise_std", 0.0))
    if noise_std > 0:
        y = y + torch.randn_like(y) * noise_std
    dropout = float(aug_cfg.get("gene_dropout_prob", 0.0))
    if dropout > 0:
        keep = torch.rand_like(y) >= dropout
        y = y * keep.to(y.dtype)
    scale_std = float(aug_cfg.get("sample_scale_std", 0.0))
    if scale_std > 0:
        scale = 1.0 + torch.randn((y.shape[0], 1), device=y.device, dtype=y.dtype) * scale_std
        y = y * scale
    return y


class LegacyDistiller:
    def __init__(self, cfg: dict[str, Any], gene_order: list[str], device: str):
        import importlib.util
        import inspect
        import torch

        model_py = cfg["model_py"]
        checkpoint = cfg["checkpoint"]
        spec = importlib.util.spec_from_file_location("lejepa_v8_legacy_distill_model", model_py)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load legacy LeJEPA model.py from {model_py}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        cls = getattr(module, "LitfoundationDXSetDual")
        ckpt = torch.load(checkpoint, map_location=torch.device("cpu"))
        sd = ckpt.get("state_dict", ckpt)
        hparams = dict(ckpt.get("hyper_parameters", {}))
        if "n_genes" not in hparams:
            gene_key = "global_encoder.gene_emb.weight"
            if gene_key not in sd:
                raise KeyError(f"Expected {gene_key} in {checkpoint}")
            hparams["n_genes"] = int(sd[gene_key].shape[0])
        init_names = set(inspect.signature(cls.__init__).parameters)
        init_names.discard("self")
        init_kwargs = {k: v for k, v in hparams.items() if k in init_names}
        init_kwargs["use_sigreg"] = False
        self.model = cls(**init_kwargs)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        critical_missing = [k for k in missing if k.startswith("global_encoder.") or k.startswith("local_encoder.")]
        if critical_missing:
            raise RuntimeError(f"Legacy distiller missing encoder checkpoint keys: {critical_missing[:10]}")
        non_sigreg_unexpected = [k for k in unexpected if not k.startswith("sigreg.")]
        if non_sigreg_unexpected:
            raise RuntimeError(f"Legacy distiller unexpected checkpoint keys: {non_sigreg_unexpected[:10]}")
        self.model = self.model.to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.encoder = self.model.global_encoder if hasattr(self.model, "global_encoder") else self.model.encoder
        self.d_model = int(self.encoder.gene_emb.weight.shape[1])
        legacy_gene_order = resolve_legacy_gene_order(cfg)
        legacy_idx = {gene: i for i, gene in enumerate(legacy_gene_order)}
        mapping = np.asarray([legacy_idx.get(gene, -1) for gene in gene_order], dtype=np.int64)
        overlap = int(np.sum(mapping >= 0))
        if overlap == 0:
            raise ValueError("Legacy distillation has zero overlapping genes with LeJEPA v8 gene order")
        self.foundationdx_to_legacy = torch.as_tensor(mapping, device=device, dtype=torch.long)
        self.overlap = overlap
        self.n_foundationdx_genes = len(gene_order)
        self.n_legacy_genes = len(legacy_gene_order)

    def encode_pooled(self, x_target, target_idx):
        import torch

        legacy_idx = self.foundationdx_to_legacy[target_idx]
        if bool((legacy_idx < 0).any()):
            raise ValueError("Legacy distillation target includes genes absent from the legacy LeJEPA gene order")
        with torch.no_grad():
            h = self.encoder.gene_emb(legacy_idx) + self.encoder.value_proj(x_target.unsqueeze(-1))
            for block in self.encoder.isabs:
                h = block(h)
            if hasattr(self.encoder, "pma"):
                return self.encoder.pma(h)[:, 0, :]
            return h.mean(dim=1)

    def metadata(self) -> dict[str, Any]:
        return {
            "legacy_d_model": int(self.d_model),
            "overlap_genes": int(self.overlap),
            "n_foundationdx_genes": int(self.n_foundationdx_genes),
            "n_legacy_genes": int(self.n_legacy_genes),
        }


def resolve_legacy_gene_order(cfg: dict[str, Any]) -> list[str]:
    path = cfg.get("gene_order_path")
    if path == "__expression_genes__":
        return gene_columns_from_header(cfg["expression_path"], cfg.get("meta_columns", []))
    if not path:
        raise ValueError("legacy distillation requires gene_order_path or __expression_genes__")
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def make_distill_projector(d_model: int, legacy_d_model: int):
    import torch.nn as nn

    return nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, legacy_d_model))


def _linear_ramp_value(ramp_cfg: dict[str, Any], epoch: int | None, *, default_end: float) -> float:
    start_weight = float(ramp_cfg.get("start_weight", ramp_cfg.get("start", default_end)))
    end_weight = float(ramp_cfg.get("end_weight", ramp_cfg.get("end", default_end)))
    if epoch is None:
        return end_weight
    start_epoch = int(ramp_cfg.get("start_epoch", 1))
    end_epoch = int(ramp_cfg.get("end_epoch", ramp_cfg.get("epochs", start_epoch)))
    if end_epoch <= start_epoch:
        return end_weight if epoch >= end_epoch else start_weight
    progress = min(1.0, max(0.0, (int(epoch) - start_epoch) / float(end_epoch - start_epoch)))
    return start_weight + progress * (end_weight - start_weight)


def effective_loss_cfg(base_cfg: dict[str, Any], variant_cfg: dict[str, Any], epoch: int | None = None) -> dict[str, Any]:
    cfg = dict(base_cfg)
    cfg.update(variant_cfg.get("loss_overrides", {}))
    ramps = dict(variant_cfg.get("loss_schedules", {}))
    if "token_weight_ramp" in variant_cfg:
        ramps["token_weight"] = variant_cfg["token_weight_ramp"]
    if "sigreg_weight_ramp" in variant_cfg:
        ramps["sigreg_weight"] = variant_cfg["sigreg_weight_ramp"]
    if "token_weight" in ramps:
        cfg["token_weight"] = _linear_ramp_value(
            ramps["token_weight"],
            epoch,
            default_end=float(cfg.get("token_weight", 1.0)),
        )
    if "sigreg_weight" in ramps:
        cfg["sigreg_weight"] = _linear_ramp_value(
            ramps["sigreg_weight"],
            epoch,
            default_end=float(cfg.get("sigreg_weight", cfg.get("sigreg_variance_weight", 0.05))),
        )
    return cfg


def effective_training_cfg(base_cfg: dict[str, Any], variant_cfg: dict[str, Any], args: argparse.Namespace | None = None) -> dict[str, Any]:
    cfg = dict(base_cfg)
    cfg.update(variant_cfg.get("training_overrides", {}))
    if args is not None and args.max_epochs is not None:
        cfg["max_epochs"] = int(args.max_epochs)
    return cfg


def resolve_target_encoder(variant_cfg: dict[str, Any], architecture: str) -> str:
    default = "local" if architecture == "global_local" else "global"
    target_encoder = str(variant_cfg.get("target_encoder", default))
    if target_encoder not in {"global", "local"}:
        raise ValueError(f"target_encoder must be 'global' or 'local', got {target_encoder!r}")
    if target_encoder == "local" and architecture != "global_local":
        raise ValueError("target_encoder='local' requires architecture='global_local'")
    return target_encoder


def objective_flags(variant_cfg: dict[str, Any]) -> dict[str, bool]:
    architecture = str(variant_cfg.get("architecture", "shared_encoder"))
    ema_target = bool(variant_cfg.get("ema_target", False))
    target_stop_gradient = bool(variant_cfg.get("target_stop_gradient", True))
    teacher_student = bool(variant_cfg.get("teacher_student", ema_target or architecture == "global_local"))
    shared_encoder = bool(variant_cfg.get("shared_encoder", architecture == "shared_encoder"))
    sigreg_all_views = bool(variant_cfg.get("sigreg_all_views", False))
    if not target_stop_gradient and ema_target:
        raise ValueError("target_stop_gradient=false is incompatible with ema_target=true")
    if shared_encoder != (architecture == "shared_encoder"):
        raise ValueError(
            f"shared_encoder={shared_encoder} disagrees with architecture={architecture!r}"
        )
    if not teacher_student and architecture != "shared_encoder":
        raise ValueError("teacher_student=false requires architecture='shared_encoder'")
    return {
        "ema_target": ema_target,
        "teacher_student": teacher_student,
        "target_stop_gradient": target_stop_gradient,
        "shared_encoder": shared_encoder,
        "sigreg_all_views": sigreg_all_views,
    }


def encode_target_views(model, target_model, x_target, target_idx, variant_cfg, target_encoder):
    flags = objective_flags(variant_cfg)
    teacher = target_model if target_model is not None else model
    if flags["target_stop_gradient"]:
        with __import__("torch").no_grad():
            target_pooled = encode_pooled(teacher, x_target, target_idx, encoder=target_encoder)
            target_tokens = (
                encode_tokens(teacher, x_target, target_idx, encoder=target_encoder)
                if variant_cfg.get("token_loss")
                else None
            )
    else:
        target_pooled = encode_pooled(model, x_target, target_idx, encoder=target_encoder)
        target_tokens = (
            encode_tokens(model, x_target, target_idx, encoder=target_encoder)
            if variant_cfg.get("token_loss")
            else None
        )
    return target_pooled, target_tokens, flags


def compute_single_pretraining_loss(
    model,
    target_model,
    predictor,
    token_predictor,
    legacy_distiller,
    distill_projector,
    x_batch,
    context_idx_np: np.ndarray,
    target_idx_np: np.ndarray,
    variant_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    aug_cfg: dict[str, Any],
    epoch: int | None = None,
) -> tuple[Any, dict[str, float]]:
    import torch
    import torch.nn.functional as F

    device = x_batch.device
    context_idx = torch.as_tensor(context_idx_np, device=device, dtype=torch.long)
    target_idx = torch.as_tensor(target_idx_np, device=device, dtype=torch.long)
    x_context = torch.gather(x_batch, 1, context_idx)
    x_target = torch.gather(x_batch, 1, target_idx)
    if bool(variant_cfg.get("augment", False)):
        x_context = augment_context(x_context, aug_cfg)

    architecture = str(variant_cfg.get("architecture", "shared_encoder"))
    target_encoder = resolve_target_encoder(variant_cfg, architecture)
    context_tokens = None
    if variant_cfg.get("token_loss") and str(variant_cfg.get("token_predictor", "pooled")) == "cross_attention":
        context_tokens = encode_tokens(model, x_context, context_idx, encoder="global")
    context_pooled = encode_pooled(model, x_context, context_idx, encoder="global")
    pred_pooled = predictor(context_pooled)

    target_pooled, target_tokens, flags = encode_target_views(
        model, target_model, x_target, target_idx, variant_cfg, target_encoder
    )

    pooled_target = target_pooled.detach() if flags["target_stop_gradient"] else target_pooled
    pooled_loss = F.mse_loss(pred_pooled, pooled_target)
    sigreg_terms = [
        sigreg_loss(context_pooled, loss_cfg),
        sigreg_loss(pred_pooled, loss_cfg),
    ]
    if flags["sigreg_all_views"]:
        sigreg_terms.append(sigreg_loss(target_pooled, loss_cfg))
    metrics: dict[str, float | int | bool] = {}

    if variant_cfg.get("token_loss"):
        target_gene_emb = unwrap_module(model).gene_emb(target_idx)
        pred_tokens = token_predictor(context_pooled, target_gene_emb, context_tokens=context_tokens)
        token_target = target_tokens.detach() if flags["target_stop_gradient"] else target_tokens
        token_loss = F.mse_loss(pred_tokens, token_target)
        sigreg_terms.append(sigreg_loss(pred_tokens, loss_cfg))
        metrics["token_loss"] = float(token_loss.detach().cpu())
    else:
        token_loss = None
        metrics["token_loss"] = 0.0

    if legacy_distiller is not None and distill_projector is not None:
        legacy_target = legacy_distiller.encode_pooled(x_target, target_idx)
        legacy_pred = distill_projector(pred_pooled)
        distill_loss = F.mse_loss(legacy_pred, legacy_target.detach())
        metrics["legacy_distill_loss"] = float(distill_loss.detach().cpu())
    else:
        distill_loss = None
        metrics["legacy_distill_loss"] = 0.0

    sigreg = torch.stack(sigreg_terms).mean()
    total = float(loss_cfg.get("pooled_weight", 1.0)) * pooled_loss
    if token_loss is not None:
        total = total + float(loss_cfg.get("token_weight", 1.0)) * token_loss
    if distill_loss is not None:
        total = total + float(loss_cfg.get("legacy_distill_weight", 0.25)) * distill_loss
    total = total + sigreg_weight(loss_cfg) * sigreg
    metrics.update(
        {
            "pooled_loss": float(pooled_loss.detach().cpu()),
            "sigreg_loss": float(sigreg.detach().cpu()),
            "variance_loss": float(sigreg.detach().cpu()),
            "n_sigreg_terms": int(len(sigreg_terms)),
            "n_variance_terms": int(len(sigreg_terms)),
            **flags,
            "token_weight": float(loss_cfg.get("token_weight", 0.0)) if token_loss is not None else 0.0,
            "sigreg_weight": float(sigreg_weight(loss_cfg)),
        }
    )
    metrics["loss"] = float(total.detach().cpu())
    return total, metrics


def compute_target_loss_from_context(
    model,
    target_model,
    token_predictor,
    legacy_distiller,
    distill_projector,
    x_batch,
    target_idx_np: np.ndarray,
    variant_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    context_pooled,
    pred_pooled,
    context_tokens=None,
) -> tuple[Any, dict[str, float]]:
    import torch
    import torch.nn.functional as F

    device = x_batch.device
    target_idx = torch.as_tensor(target_idx_np, device=device, dtype=torch.long)
    x_target = torch.gather(x_batch, 1, target_idx)

    architecture = str(variant_cfg.get("architecture", "shared_encoder"))
    target_encoder = resolve_target_encoder(variant_cfg, architecture)
    target_pooled, target_tokens, flags = encode_target_views(
        model, target_model, x_target, target_idx, variant_cfg, target_encoder
    )

    pooled_target = target_pooled.detach() if flags["target_stop_gradient"] else target_pooled
    pooled_loss = F.mse_loss(pred_pooled, pooled_target)
    sigreg_terms = [
        sigreg_loss(context_pooled, loss_cfg),
        sigreg_loss(pred_pooled, loss_cfg),
    ]
    if flags["sigreg_all_views"]:
        sigreg_terms.append(sigreg_loss(target_pooled, loss_cfg))
    metrics: dict[str, float | int | bool] = {}

    if variant_cfg.get("token_loss"):
        target_gene_emb = unwrap_module(model).gene_emb(target_idx)
        pred_tokens = token_predictor(context_pooled, target_gene_emb, context_tokens=context_tokens)
        token_target = target_tokens.detach() if flags["target_stop_gradient"] else target_tokens
        token_loss = F.mse_loss(pred_tokens, token_target)
        sigreg_terms.append(sigreg_loss(pred_tokens, loss_cfg))
        metrics["token_loss"] = float(token_loss.detach().cpu())
    else:
        token_loss = None
        metrics["token_loss"] = 0.0

    if legacy_distiller is not None and distill_projector is not None:
        legacy_target = legacy_distiller.encode_pooled(x_target, target_idx)
        legacy_pred = distill_projector(pred_pooled)
        distill_loss = F.mse_loss(legacy_pred, legacy_target.detach())
        metrics["legacy_distill_loss"] = float(distill_loss.detach().cpu())
    else:
        distill_loss = None
        metrics["legacy_distill_loss"] = 0.0

    sigreg = torch.stack(sigreg_terms).mean()
    total = float(loss_cfg.get("pooled_weight", 1.0)) * pooled_loss
    if token_loss is not None:
        total = total + float(loss_cfg.get("token_weight", 1.0)) * token_loss
    if distill_loss is not None:
        total = total + float(loss_cfg.get("legacy_distill_weight", 0.25)) * distill_loss
    total = total + sigreg_weight(loss_cfg) * sigreg
    metrics.update(
        {
            "pooled_loss": float(pooled_loss.detach().cpu()),
            "sigreg_loss": float(sigreg.detach().cpu()),
            "variance_loss": float(sigreg.detach().cpu()),
            "n_sigreg_terms": int(len(sigreg_terms)),
            "n_variance_terms": int(len(sigreg_terms)),
            **flags,
            "token_weight": float(loss_cfg.get("token_weight", 0.0)) if token_loss is not None else 0.0,
            "sigreg_weight": float(sigreg_weight(loss_cfg)),
        }
    )
    metrics["loss"] = float(total.detach().cpu())
    return total, metrics


def compute_pretraining_loss(
    model,
    target_model,
    predictor,
    token_predictor,
    legacy_distiller,
    distill_projector,
    x_batch,
    context_idx_np: np.ndarray,
    target_idx_np: np.ndarray,
    variant_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    aug_cfg: dict[str, Any],
    epoch: int | None = None,
) -> tuple[Any, dict[str, float]]:
    import torch

    resolved_loss_cfg = effective_loss_cfg(loss_cfg, variant_cfg, epoch=epoch)
    if getattr(target_idx_np, "ndim", 2) != 3:
        return compute_single_pretraining_loss(
            model,
            target_model,
            predictor,
            token_predictor,
            legacy_distiller,
            distill_projector,
            x_batch,
            context_idx_np,
            target_idx_np,
            variant_cfg,
            resolved_loss_cfg,
            aug_cfg,
            epoch=epoch,
        )

    context_idx = torch.as_tensor(context_idx_np, device=x_batch.device, dtype=torch.long)
    x_context = torch.gather(x_batch, 1, context_idx)
    if bool(variant_cfg.get("augment", False)):
        x_context = augment_context(x_context, aug_cfg)
    context_tokens = None
    if variant_cfg.get("token_loss") and str(variant_cfg.get("token_predictor", "pooled")) == "cross_attention":
        context_tokens = encode_tokens(model, x_context, context_idx, encoder="global")
    context_pooled = encode_pooled(model, x_context, context_idx, encoder="global")
    pred_pooled = predictor(context_pooled)

    losses = []
    metrics_by_view = []
    for view_idx in range(target_idx_np.shape[0]):
        loss, metrics = compute_target_loss_from_context(
            model,
            target_model,
            token_predictor,
            legacy_distiller,
            distill_projector,
            x_batch,
            target_idx_np[view_idx],
            variant_cfg,
            resolved_loss_cfg,
            context_pooled,
            pred_pooled,
            context_tokens=context_tokens,
        )
        losses.append(loss)
        metrics_by_view.append(metrics)
    total = torch.stack(losses).mean()
    merged: dict[str, float | int | bool] = {}
    for key in metrics_by_view[0]:
        values = [m[key] for m in metrics_by_view]
        if isinstance(values[0], bool):
            merged[key] = bool(values[0])
        elif isinstance(values[0], int):
            merged[key] = int(round(float(np.mean(values))))
        else:
            merged[key] = float(np.mean(values))
    merged["loss"] = float(total.detach().cpu())
    merged["n_target_views"] = int(target_idx_np.shape[0])
    return total, merged


def backward_multiview_no_stop_gradient(
    model,
    target_model,
    predictor,
    token_predictor,
    legacy_distiller,
    distill_projector,
    x_batch,
    context_idx_np: np.ndarray,
    target_idx_np: np.ndarray,
    variant_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    aug_cfg: dict[str, Any],
    epoch: int | None = None,
) -> dict[str, float | int | bool]:
    """Backpropagate target views one at a time while retaining one context graph."""
    import torch

    flags = objective_flags(variant_cfg)
    if flags["target_stop_gradient"] or getattr(target_idx_np, "ndim", 2) != 3:
        raise ValueError("Sequential multiview backward requires 3D targets and target_stop_gradient=false")
    resolved_loss_cfg = effective_loss_cfg(loss_cfg, variant_cfg, epoch=epoch)
    context_idx = torch.as_tensor(context_idx_np, device=x_batch.device, dtype=torch.long)
    x_context = torch.gather(x_batch, 1, context_idx)
    if bool(variant_cfg.get("augment", False)):
        x_context = augment_context(x_context, aug_cfg)
    context_tokens = None
    if variant_cfg.get("token_loss") and str(variant_cfg.get("token_predictor", "pooled")) == "cross_attention":
        context_tokens = encode_tokens(model, x_context, context_idx, encoder="global")
    context_pooled = encode_pooled(model, x_context, context_idx, encoder="global")
    pred_pooled = predictor(context_pooled)

    metrics_by_view = []
    n_views = int(target_idx_np.shape[0])
    for view_idx in range(n_views):
        loss, metrics = compute_target_loss_from_context(
            model,
            target_model,
            token_predictor,
            legacy_distiller,
            distill_projector,
            x_batch,
            target_idx_np[view_idx],
            variant_cfg,
            resolved_loss_cfg,
            context_pooled,
            pred_pooled,
            context_tokens=context_tokens,
        )
        (loss / n_views).backward(retain_graph=view_idx < n_views - 1)
        metrics_by_view.append(metrics)
        del loss

    merged: dict[str, float | int | bool] = {}
    for key in metrics_by_view[0]:
        values = [m[key] for m in metrics_by_view]
        if isinstance(values[0], bool):
            merged[key] = bool(values[0])
        elif isinstance(values[0], int):
            merged[key] = int(round(float(np.mean(values))))
        else:
            merged[key] = float(np.mean(values))
    merged["n_target_views"] = n_views
    merged["sequential_target_backward"] = True
    return merged


def ema_update(student, teacher, momentum: float) -> None:
    student = unwrap_module(student)
    teacher = unwrap_module(teacher)
    with __import__("torch").no_grad():
        for p_s, p_t in zip(student.parameters(), teacher.parameters()):
            p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)


def resolve_variant(cfg: dict[str, Any], variant: str) -> tuple[str, dict[str, Any]]:
    variants = cfg["variants"]
    if variant in variants:
        return variant, dict(variants[variant])
    for matrix_id, entry in variants.items():
        if entry.get("name") == variant:
            return matrix_id, dict(entry)
    raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(variants)} or variant names")


def save_checkpoint(
    outdir: Path,
    *,
    model,
    predictor,
    token_predictor,
    distill_projector,
    target_model,
    optimizer,
    epoch: int,
    best_val_loss: float,
    best_metric_name: str | None = None,
    best_metric_value: float | None = None,
    model_config: dict[str, Any],
    run_metadata: dict[str, Any],
    checkpoint_filename: str = "checkpoint.pt",
    state_dict_filename: str = "state_dict.pt",
) -> None:
    import torch

    payload = {
        "format": "lejepa_v8_checkpoint",
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "best_metric_name": best_metric_name or "val_loss",
        "best_metric_value": float(best_val_loss if best_metric_value is None else best_metric_value),
        "model_config": model_config,
        "run_metadata": run_metadata,
        "model_state_dict": unwrap_module(model).state_dict(),
        "predictor_state_dict": unwrap_module(predictor).state_dict(),
        "token_predictor_state_dict": unwrap_module(token_predictor).state_dict() if token_predictor is not None else None,
        "distill_projector_state_dict": unwrap_module(distill_projector).state_dict() if distill_projector is not None else None,
        "target_model_state_dict": unwrap_module(target_model).state_dict() if target_model is not None else None,
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(payload, outdir / checkpoint_filename)
    torch.save(unwrap_module(model).state_dict(), outdir / state_dict_filename)


def run_training(args: argparse.Namespace) -> int:
    cfg = read_config(args.config)
    matrix_id, variant_cfg = resolve_variant(cfg, args.variant)
    training_cfg = effective_training_cfg(cfg["training"], variant_cfg, args)
    loss_cfg = effective_loss_cfg(cfg["loss"], variant_cfg)
    if args.dataset not in cfg["datasets"]:
        raise ValueError(f"Unknown dataset {args.dataset!r}; expected {sorted(cfg['datasets'])}")
    dataset_cfg = dict(cfg["datasets"][args.dataset])
    flags = objective_flags(variant_cfg)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 0))
    seed_everything(seed, bool(training_cfg.get("deterministic_algorithms", True)))

    gene_order = resolve_gene_order(cfg)
    if args.smoke_limit_genes is not None:
        gene_order = gene_order[: int(args.smoke_limit_genes)]
    pathway_preflight = None
    if uses_pathway_modules(variant_cfg):
        pathway_resolution = resolve_pathway_gmt(cfg["masks"])
        cfg["masks"]["pathway_gmt"] = pathway_resolution["path"]
        modules, module_stats = read_gmt_modules(
            pathway_resolution["path"],
            {g: i for i, g in enumerate(gene_order)},
            min_overlap=int(cfg["masks"].get("pathway_min_overlap", 8)),
            max_overlap=int(cfg["masks"].get("pathway_max_overlap", 512)),
        )
        if not modules:
            raise ValueError(
                f"{variant_cfg.get('mask_strategy')} resolved a GMT but no modules survived overlap filtering; "
                "LeJEPA v8 forbids contiguous gene-order fallback"
            )
        pathway_preflight = {**pathway_resolution, "module_filter_stats": module_stats}
    if args.preflight_pathways_only:
        print(json.dumps({"variant": variant_cfg["name"], "pathway_preflight": pathway_preflight}, indent=2))
        return 0

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from lejepa_v8.model import FoundationDXConfig, FoundationDXModel

    x, sample_ids, preprocessing = read_expression_dataset(
        dataset_cfg,
        gene_order,
        max_samples=args.smoke_limit_samples,
        seed=seed,
    )
    split_source = training_cfg.get("reuse_split_path")
    if split_source:
        train_idx, val_idx, split_provenance = load_verified_split(split_source, sample_ids)
    else:
        train_idx, val_idx = make_train_val_split(len(x), float(training_cfg["val_fraction"]), seed)
        split_provenance = {"source_path": None, "source_sha256": None, "sample_ids_verified": False}
    if bool(dataset_cfg.get("standardize", True)):
        x_train, x_val, standardize_stats = standardize_train_val(x, train_idx, val_idx)
        preprocessing["standardization"] = standardize_stats
    else:
        x_train = x[train_idx].astype(np.float32)
        x_val = x[val_idx].astype(np.float32)
        preprocessing["standardization"] = None

    dataset_prefix = str(dataset_cfg.get("name_prefix", "")).strip("_")
    model_name = variant_cfg.get("model_name")
    if not model_name:
        model_name = f"{dataset_prefix}_{variant_cfg['name']}" if dataset_prefix else str(variant_cfg["name"])
    output_root = Path(args.output_root or cfg["output_root"]).resolve()
    outdir = output_root / model_name
    outdir.mkdir(parents=True, exist_ok=True)

    max_epochs = int(training_cfg["max_epochs"])
    patience = int(training_cfg["early_stopping_patience"])
    checkpoint_metric = str(training_cfg.get("checkpoint_metric", training_cfg.get("monitor", "val_loss")))
    resume_payload = None
    resume_epoch = 0
    resume_lineage = None
    if args.resume_checkpoint:
        resume_checkpoint = Path(args.resume_checkpoint).resolve()
        resume_metrics = Path(args.resume_metrics).resolve() if args.resume_metrics else None
        if resume_metrics is None:
            raise ValueError("--resume-metrics is required with --resume-checkpoint")
        resume_payload = torch.load(resume_checkpoint, map_location=torch.device("cpu"))
        if not isinstance(resume_payload, dict) or resume_payload.get("format") != "lejepa_v8_checkpoint":
            raise ValueError(f"Unsupported resume checkpoint format: {resume_checkpoint}")
        resume_epoch = int(resume_payload["epoch"])
        if resume_epoch >= max_epochs:
            raise ValueError(f"Resume epoch {resume_epoch} must be below max_epochs={max_epochs}")
        prior_metadata = dict(resume_payload.get("run_metadata") or {})
        expected_flags = objective_flags(variant_cfg)
        for key, expected in expected_flags.items():
            if key in prior_metadata and bool(prior_metadata[key]) != bool(expected):
                raise ValueError(f"Resume objective mismatch for {key}: {prior_metadata[key]} != {expected}")
        if prior_metadata.get("dataset") not in {None, args.dataset}:
            raise ValueError(
                f"Resume dataset mismatch: checkpoint={prior_metadata.get('dataset')} current={args.dataset}"
            )
        resume_lineage = {
            "mode": "best_checkpoint_continuation",
            "source_checkpoint": str(resume_checkpoint),
            "source_checkpoint_sha256": sha256_file(resume_checkpoint),
            "source_metrics": str(resume_metrics),
            "source_metrics_sha256": sha256_file(resume_metrics),
            "resume_epoch": int(resume_epoch),
            "redo_from_epoch": int(resume_epoch + 1),
            "source_job_last_completed_epoch": int(args.resume_source_last_epoch or resume_epoch),
            "exact_rng_continuation": False,
            "rng_note": "The source checkpoint did not store RNG or mask-sampler state; epochs after the best checkpoint are redone stochastically.",
        }

    resolved_cfg = copy.deepcopy(cfg)
    resolved_cfg["training"] = training_cfg
    resolved_cfg["resolved_run"] = {
        "matrix_id": matrix_id,
        "variant": variant_cfg,
        "dataset": args.dataset,
        "model_name": model_name,
        "seed": seed,
        "output_dir": str(outdir),
        "pathway_preflight": pathway_preflight,
        "resume": resume_lineage,
    }
    write_yaml(outdir / "config.yaml", resolved_cfg)
    (outdir / "versions.txt").write_text(collect_versions())
    (outdir / "gene_names.txt").write_text("\n".join(gene_order) + "\n")
    write_json(outdir / "preprocessing.json", preprocessing)
    write_json(
        outdir / "train_val_split.json",
        {
            "seed": seed,
            "val_fraction": float(training_cfg["val_fraction"]),
            "train_indices": [int(i) for i in train_idx],
            "val_indices": [int(i) for i in val_idx],
            "train_sample_ids": [sample_ids[int(i)] for i in train_idx],
            "val_sample_ids": [sample_ids[int(i)] for i in val_idx],
            "reused_split": split_provenance,
        },
    )
    dataset_hashes = {"expression_sha256": sha256_file(dataset_cfg["expression_path"])}
    mapping_spec = dataset_cfg.get("expression_column_mapping")
    if mapping_spec and mapping_spec.get("gene_symbol_map"):
        dataset_hashes["gene_symbol_map_sha256"] = sha256_file(mapping_spec["gene_symbol_map"])
    provenance = {
        "dataset": args.dataset,
        "dataset_path": str(Path(dataset_cfg["expression_path"]).resolve()),
        "dataset_hashes": dataset_hashes,
        "resolved_config_sha256": sha256_file(outdir / "config.yaml"),
        "gene_order_sha256": sha256_file(outdir / "gene_names.txt"),
        "train_val_split_sha256": sha256_file(outdir / "train_val_split.json"),
        "split_source": split_provenance,
        "checkpoint_sha256": None,
        "state_dict_sha256": None,
    }
    write_json(outdir / "provenance.json", provenance)

    if resume_payload is not None and args.preserve_resume_checkpoint:
        fixed_checkpoint_path = outdir / f"checkpoint_epoch{resume_epoch:03d}.pt"
        shutil.copy2(Path(args.resume_checkpoint).resolve(), fixed_checkpoint_path)
        shutil.copy2(Path(args.resume_checkpoint).resolve(), outdir / "checkpoint.pt")
        if not args.resume_state_dict:
            raise ValueError("--resume-state-dict is required with --preserve-resume-checkpoint")
        resume_state_dict = Path(args.resume_state_dict).resolve()
        shutil.copy2(resume_state_dict, outdir / f"state_dict_epoch{resume_epoch:03d}.pt")
        shutil.copy2(resume_state_dict, outdir / "state_dict.pt")

    if str(training_cfg.get("device", "auto")) == "cpu":
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(
            "[DEVICE] "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
            f"cuda_count={torch.cuda.device_count()} "
            f"device_name={torch.cuda.get_device_name(0)}",
            flush=True,
        )
    else:
        print(
            "[DEVICE] no CUDA visible; training will run on CPU. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}",
            flush=True,
        )

    model_config = {
        "n_genes": len(gene_order),
        **dict(cfg["model"]),
        **dict(variant_cfg.get("model_overrides", {})),
        "architecture": str(variant_cfg.get("architecture", cfg["model"].get("architecture", "shared_encoder"))),
    }
    model = FoundationDXModel(FoundationDXConfig(**model_config)).to(device)
    target_model = None
    if flags["ema_target"]:
        target_model = copy.deepcopy(model).to(device).eval()
        for p in target_model.parameters():
            p.requires_grad_(False)
    predictor = make_predictor(model.d_model).to(device)
    token_predictor = (
        TargetTokenPredictor.build(
            model.d_model,
            mode=str(variant_cfg.get("token_predictor", "pooled")),
            n_heads=int(model_config["n_heads"]),
            dropout=float(model_config["dropout"]),
        ).to(device)
        if variant_cfg.get("token_loss")
        else None
    )
    legacy_distiller = None
    distill_projector = None
    if bool(variant_cfg.get("legacy_distill", False)):
        legacy_cfg = dict(cfg.get("legacy_distillation", {}))
        legacy_cfg.update(variant_cfg.get("legacy_distillation", {}))
        legacy_distiller = LegacyDistiller(legacy_cfg, gene_order, device)
        distill_projector = make_distill_projector(model.d_model, legacy_distiller.d_model).to(device)

    visible_cuda_count = torch.cuda.device_count() if device == "cuda" else 0
    using_data_parallel = bool(training_cfg.get("data_parallel", True)) and visible_cuda_count > 1
    if using_data_parallel:
        print(
            "[MULTI_GPU] "
            f"wrapping LeJEPA v8 modules with torch.nn.DataParallel over {visible_cuda_count} visible devices; "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}",
            flush=True,
        )
        model = torch.nn.DataParallel(model)
        predictor = torch.nn.DataParallel(predictor)
        if token_predictor is not None:
            token_predictor = torch.nn.DataParallel(token_predictor)
        if distill_projector is not None:
            distill_projector = torch.nn.DataParallel(distill_projector)
        if target_model is not None:
            target_model = torch.nn.DataParallel(target_model).eval()

    params = list(model.parameters()) + list(predictor.parameters())
    if token_predictor is not None:
        params += list(token_predictor.parameters())
    if distill_projector is not None:
        params += list(distill_projector.parameters())
    lr = variant_cfg.get("lr")
    if lr is None:
        lr_by_objective = training_cfg.get("lr_by_objective", {})
        lr = lr_by_objective.get(variant_cfg.get("objective"), training_cfg.get("lr", 0.0001))
    optimizer = torch.optim.AdamW(
        params,
        lr=float(lr),
        weight_decay=float(training_cfg["weight_decay"]),
    )

    if resume_payload is not None:
        checkpoint_model_config = dict(resume_payload.get("model_config") or {})
        if checkpoint_model_config != model_config:
            raise ValueError("Resume checkpoint model_config does not match the resolved continuation model_config")
        unwrap_module(model).load_state_dict(resume_payload["model_state_dict"], strict=True)
        unwrap_module(predictor).load_state_dict(resume_payload["predictor_state_dict"], strict=True)
        if token_predictor is not None:
            unwrap_module(token_predictor).load_state_dict(resume_payload["token_predictor_state_dict"], strict=True)
        elif resume_payload.get("token_predictor_state_dict") is not None:
            raise ValueError("Resume checkpoint contains a token predictor but the current run does not")
        if distill_projector is not None:
            unwrap_module(distill_projector).load_state_dict(
                resume_payload["distill_projector_state_dict"], strict=True
            )
        elif resume_payload.get("distill_projector_state_dict") is not None:
            raise ValueError("Resume checkpoint contains a distillation projector but the current run does not")
        if target_model is not None:
            unwrap_module(target_model).load_state_dict(resume_payload["target_model_state_dict"], strict=True)
        elif resume_payload.get("target_model_state_dict") is not None:
            raise ValueError("Resume checkpoint contains an EMA target model but the current run does not")
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        print(
            f"[RESUME] checkpoint={Path(args.resume_checkpoint).resolve()} epoch={resume_epoch} "
            f"next_epoch={resume_epoch + 1} max_epochs={max_epochs}",
            flush=True,
        )

    train_ds = TensorDataset(torch.from_numpy(x_train))
    val_ds = TensorDataset(torch.from_numpy(x_val))
    generator = torch.Generator()
    generator.manual_seed(seed)
    batch_size = int(training_cfg["batch_size"])
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(training_cfg.get("num_workers", 0)),
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    sampler = MaskSampler(
        len(gene_order),
        cfg["masks"],
        variant_cfg,
        seed=seed,
        gene_order=gene_order,
        x_train=x_train if uses_coexpression_modules(variant_cfg) else None,
    )
    val_sampler = MaskSampler(
        len(gene_order),
        cfg["masks"],
        variant_cfg,
        seed=seed + 17,
        gene_order=gene_order,
        x_train=x_train if uses_coexpression_modules(variant_cfg) else None,
    )

    metrics: list[dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    checkpoint_min_epoch = int(training_cfg.get("checkpoint_min_epoch", 1))
    if checkpoint_min_epoch < 1:
        raise ValueError(f"checkpoint_min_epoch must be >= 1, got {checkpoint_min_epoch}")
    fixed_checkpoint_epochs = {int(e) for e in training_cfg.get("fixed_checkpoint_epochs", [])}
    if resume_payload is not None and args.preserve_resume_checkpoint:
        fixed_checkpoint_epochs.add(int(resume_epoch))
    fixed_checkpoint_epochs = sorted(fixed_checkpoint_epochs)
    if any(epoch < 1 for epoch in fixed_checkpoint_epochs):
        raise ValueError(f"fixed_checkpoint_epochs must all be >= 1, got {fixed_checkpoint_epochs}")
    if any(epoch > max_epochs for epoch in fixed_checkpoint_epochs):
        raise ValueError(
            f"fixed_checkpoint_epochs must be <= max_epochs={max_epochs}, got {fixed_checkpoint_epochs}"
        )
    fixed_checkpoint_rows: dict[int, dict[str, Any]] = {}
    start_epoch = 1
    if resume_payload is not None:
        checkpoint_best = float(resume_payload.get("best_metric_value", resume_payload["best_val_loss"]))
        metrics, resume_best_row = load_resume_metrics(
            args.resume_metrics,
            resume_epoch=resume_epoch,
            checkpoint_metric=checkpoint_metric,
            checkpoint_best=checkpoint_best,
        )
        best_val = checkpoint_best
        best_epoch = int(resume_epoch)
        start_epoch = int(resume_epoch + 1)
        if args.preserve_resume_checkpoint:
            fixed_checkpoint_rows[int(resume_epoch)] = dict(resume_best_row)
    run_metadata = {
        "family": "lejepa_v8",
        "model_name": model_name,
        "matrix_id": matrix_id,
        "variant": variant_cfg["name"],
        "dataset": args.dataset,
        "seed": seed,
        "data_parallel": using_data_parallel,
        "visible_cuda_device_count": int(visible_cuda_count),
        "architecture": model_config["architecture"],
        "model_architecture_description": variant_cfg.get("model_architecture_description"),
        "mask_strategy": variant_cfg.get("mask_strategy"),
        "mask_policy_description": variant_cfg.get("mask_policy_description"),
        **flags,
        "objective": str(variant_cfg.get("objective", "sigreg")),
        "objective_description": variant_cfg.get("objective_description"),
        "token_predictor": variant_cfg.get("token_predictor", "pooled") if variant_cfg.get("token_loss") else None,
        "evidence_status": variant_cfg.get("evidence_status"),
        "max_epochs": int(max_epochs),
        "early_stopping_patience": int(patience),
        "learning_rate": float(lr),
        "checkpoint_selection": f"best_pretraining_{checkpoint_metric}",
        "checkpoint_metric": checkpoint_metric,
        "checkpoint_min_epoch": int(checkpoint_min_epoch),
        "fixed_checkpoint_epochs": fixed_checkpoint_epochs,
        "loss_config": loss_cfg,
        "legacy_distillation": None if legacy_distiller is None else legacy_distiller.metadata(),
        "pathway_preflight": pathway_preflight,
        "resume_lineage": resume_lineage,
    }

    termination_reason = "max_epochs"
    for epoch in range(start_epoch, max_epochs + 1):
        sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)
        model.train()
        predictor.train()
        if token_predictor is not None:
            token_predictor.train()
        if distill_projector is not None:
            distill_projector.train()
        train_losses = []
        train_parts: list[dict[str, float]] = []
        for (xb,) in train_loader:
            xb = xb.to(device, dtype=torch.float32)
            ctx, tgt = sampler.sample(xb.shape[0], update_counts=True)
            optimizer.zero_grad(set_to_none=True)
            flags = objective_flags(variant_cfg)
            if not flags["target_stop_gradient"] and getattr(tgt, "ndim", 2) == 3:
                parts = backward_multiview_no_stop_gradient(
                    model,
                    target_model,
                    predictor,
                    token_predictor,
                    legacy_distiller,
                    distill_projector,
                    xb,
                    ctx,
                    tgt,
                    variant_cfg,
                    cfg["loss"],
                    cfg.get("augmentations", {}),
                    epoch=epoch,
                )
                loss_value = float(parts["loss"])
            else:
                loss, parts = compute_pretraining_loss(
                    model,
                    target_model,
                    predictor,
                    token_predictor,
                    legacy_distiller,
                    distill_projector,
                    xb,
                    ctx,
                    tgt,
                    variant_cfg,
                    cfg["loss"],
                    cfg.get("augmentations", {}),
                    epoch=epoch,
                )
                loss.backward()
                loss_value = float(loss.detach().cpu())
            clip = training_cfg.get("grad_clip_norm")
            if clip:
                torch.nn.utils.clip_grad_norm_(params, float(clip))
            optimizer.step()
            if target_model is not None:
                ema_update(model, target_model, float(loss_cfg.get("ema_momentum", 0.996)))
            train_losses.append(loss_value)
            train_parts.append(parts)

        model.eval()
        predictor.eval()
        if token_predictor is not None:
            token_predictor.eval()
        if distill_projector is not None:
            distill_projector.eval()
        val_losses = []
        val_parts: list[dict[str, float]] = []
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device, dtype=torch.float32)
                ctx, tgt = val_sampler.sample(xb.shape[0], update_counts=False)
                loss, parts = compute_pretraining_loss(
                    model,
                    target_model,
                    predictor,
                    token_predictor,
                    legacy_distiller,
                    distill_projector,
                    xb,
                    ctx,
                    tgt,
                    variant_cfg,
                    cfg["loss"],
                    cfg.get("augmentations", {}),
                    epoch=epoch,
                )
                val_losses.append(float(loss.detach().cpu()))
                val_parts.append(parts)

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "train_pooled_loss": float(np.mean([p["pooled_loss"] for p in train_parts])),
            "val_pooled_loss": float(np.mean([p["pooled_loss"] for p in val_parts])),
            "train_token_loss": float(np.mean([p["token_loss"] for p in train_parts])),
            "val_token_loss": float(np.mean([p["token_loss"] for p in val_parts])),
            "train_legacy_distill_loss": float(np.mean([p["legacy_distill_loss"] for p in train_parts])),
            "val_legacy_distill_loss": float(np.mean([p["legacy_distill_loss"] for p in val_parts])),
            "train_sigreg_loss": float(np.mean([p["sigreg_loss"] for p in train_parts])),
            "val_sigreg_loss": float(np.mean([p["sigreg_loss"] for p in val_parts])),
            "train_variance_loss": float(np.mean([p["variance_loss"] for p in train_parts])),
            "val_variance_loss": float(np.mean([p["variance_loss"] for p in val_parts])),
            "train_token_weight": float(np.mean([p["token_weight"] for p in train_parts])),
            "val_token_weight": float(np.mean([p["token_weight"] for p in val_parts])),
            "train_sigreg_weight": float(np.mean([p["sigreg_weight"] for p in train_parts])),
            "val_sigreg_weight": float(np.mean([p["sigreg_weight"] for p in val_parts])),
        }
        metrics.append(row)
        pd.DataFrame(metrics).to_csv(outdir / "metrics.csv", index=False)
        print(
            f"[EPOCH] {model_name} epoch={epoch} train_loss={row['train_loss']:.6f} "
            f"val_loss={row['val_loss']:.6f}",
            flush=True,
        )
        if checkpoint_metric not in row:
            raise KeyError(f"checkpoint_metric={checkpoint_metric!r} is not in epoch metrics: {sorted(row)}")
        monitor_value = float(row[checkpoint_metric])
        if epoch in fixed_checkpoint_epochs:
            fixed_checkpoint_rows[epoch] = dict(row)
            save_checkpoint(
                outdir,
                model=model,
                predictor=predictor,
                token_predictor=token_predictor,
                distill_projector=distill_projector,
                target_model=target_model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_loss=monitor_value,
                best_metric_name=checkpoint_metric,
                best_metric_value=monitor_value,
                model_config=model_config,
                run_metadata={
                    **run_metadata,
                    "checkpoint_selection": f"fixed_epoch_{epoch:03d}",
                    "fixed_epoch": int(epoch),
                },
                checkpoint_filename=f"checkpoint_epoch{epoch:03d}.pt",
                state_dict_filename=f"state_dict_epoch{epoch:03d}.pt",
            )
            print(f"[FIXED_CHECKPOINT] epoch={epoch} path={outdir / f'checkpoint_epoch{epoch:03d}.pt'}", flush=True)
        checkpoint_eligible = epoch >= checkpoint_min_epoch
        if checkpoint_eligible and monitor_value < best_val:
            best_val = monitor_value
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(
                outdir,
                model=model,
                predictor=predictor,
                token_predictor=token_predictor,
                distill_projector=distill_projector,
                target_model=target_model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_loss=best_val,
                best_metric_name=checkpoint_metric,
                best_metric_value=monitor_value,
                model_config=model_config,
                run_metadata=run_metadata,
            )
        elif not checkpoint_eligible:
            print(
                f"[CHECKPOINT_WAIT] epoch={epoch} {checkpoint_metric}={monitor_value:.6f} "
                f"min_epoch={checkpoint_min_epoch}",
                flush=True,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                termination_reason = "early_stopping"
                print(
                    f"[EARLY_STOP] epoch={epoch} best_epoch={best_epoch} "
                    f"{checkpoint_metric}={best_val:.6f}",
                    flush=True,
                )
                break

    if best_epoch <= 0:
        raise RuntimeError(
            f"{model_name}: no checkpoint was saved; max_epochs={max_epochs} "
            f"checkpoint_min_epoch={checkpoint_min_epoch}"
        )

    mask_stats = sampler.stats(gene_order)
    if resume_payload is not None:
        mask_stats.update(
            {
                "scope": "continuation_epochs_only",
                "continuation_start_epoch": int(start_epoch),
                "continuation_end_epoch": int(metrics[-1]["epoch"]),
                "prior_sampler_state_available": False,
                "prior_epochs_excluded": [1, int(resume_epoch)],
            }
        )
    else:
        mask_stats["scope"] = "full_run"
    write_json(outdir / "mask_stats.json", mask_stats)
    provenance["checkpoint_sha256"] = sha256_file(outdir / "checkpoint.pt")
    provenance["state_dict_sha256"] = sha256_file(outdir / "state_dict.pt")
    write_json(outdir / "provenance.json", provenance)
    manifest = {
        "family": "lejepa_v8",
        "model": model_name,
        "matrix_id": matrix_id,
        "variant": variant_cfg["name"],
        "dataset": args.dataset,
        "seed": seed,
        "supports_tokens": True,
        "supports_native": True,
        "checkpoint": str(outdir / "checkpoint.pt"),
        "state_dict": str(outdir / "state_dict.pt"),
        "gene_order_path": str(outdir / "gene_names.txt"),
        "preprocessing_path": str(outdir / "preprocessing.json"),
        "config_path": str(outdir / "config.yaml"),
        "metrics_path": str(outdir / "metrics.csv"),
        "mask_stats_path": str(outdir / "mask_stats.json"),
        "train_val_split_path": str(outdir / "train_val_split.json"),
        "versions_path": str(outdir / "versions.txt"),
        "provenance_path": str(outdir / "provenance.json"),
        "dataset_hashes": provenance["dataset_hashes"],
        "resolved_config_sha256": provenance["resolved_config_sha256"],
        "gene_order_sha256": provenance["gene_order_sha256"],
        "train_val_split_sha256": provenance["train_val_split_sha256"],
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "state_dict_sha256": provenance["state_dict_sha256"],
        "split_source": split_provenance,
        "model_config": model_config,
        "architecture": model_config["architecture"],
        "model_architecture_description": variant_cfg.get("model_architecture_description"),
        "objective": str(variant_cfg.get("objective", "sigreg")),
        "objective_description": variant_cfg.get("objective_description"),
        "mask_strategy": variant_cfg.get("mask_strategy"),
        "mask_policy_description": variant_cfg.get("mask_policy_description"),
        **flags,
        "token_predictor": variant_cfg.get("token_predictor", "pooled") if variant_cfg.get("token_loss") else None,
        "evidence_status": variant_cfg.get("evidence_status"),
        "max_epochs": int(max_epochs),
        "early_stopping_patience": int(patience),
        "learning_rate": float(lr),
        "checkpoint_selection": f"best_pretraining_{checkpoint_metric}",
        "checkpoint_metric": checkpoint_metric,
        "checkpoint_min_epoch": int(checkpoint_min_epoch),
        "fixed_checkpoint_epochs": fixed_checkpoint_epochs,
        "loss_config": loss_cfg,
        "legacy_distillation": None if legacy_distiller is None else legacy_distiller.metadata(),
        "pathway_preflight": pathway_preflight,
        "resume_lineage": resume_lineage,
        "termination_reason": termination_reason,
        "last_completed_epoch": int(metrics[-1]["epoch"]),
        "mask_stats_scope": mask_stats["scope"],
        "data_parallel": bool(using_data_parallel),
        "visible_cuda_device_count": int(visible_cuda_count),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "best_metric_name": checkpoint_metric,
        "best_metric_value": float(best_val),
        "mask_coverage": {
            "min_context_count": mask_stats["min_context_count"],
            "min_target_count": mask_stats["min_target_count"],
        },
    }
    fixed_checkpoint_records = []
    for fixed_epoch in fixed_checkpoint_epochs:
        if fixed_epoch not in fixed_checkpoint_rows:
            raise RuntimeError(f"{model_name}: missing fixed checkpoint for epoch {fixed_epoch}")
        fixed_row = fixed_checkpoint_rows[fixed_epoch]
        fixed_model_name = f"{model_name}_epoch{fixed_epoch:03d}"
        checkpoint_path = outdir / f"checkpoint_epoch{fixed_epoch:03d}.pt"
        state_dict_path = outdir / f"state_dict_epoch{fixed_epoch:03d}.pt"
        fixed_manifest_path = outdir / f"manifest_epoch{fixed_epoch:03d}.json"
        fixed_manifest = copy.deepcopy(manifest)
        fixed_manifest.update(
            {
                "model": fixed_model_name,
                "base_model": model_name,
                "variant": f"{variant_cfg['name']}_epoch{fixed_epoch:03d}",
                "checkpoint": str(checkpoint_path),
                "state_dict": str(state_dict_path),
                "manifest_path": str(fixed_manifest_path),
                "checkpoint_selection": f"fixed_epoch_{fixed_epoch:03d}",
                "fixed_epoch": int(fixed_epoch),
                "best_epoch": int(fixed_epoch),
                "best_val_loss": float(fixed_row["val_loss"]),
                "best_metric_name": checkpoint_metric,
                "best_metric_value": float(fixed_row[checkpoint_metric]),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "state_dict_sha256": sha256_file(state_dict_path),
            }
        )
        write_json(fixed_manifest_path, fixed_manifest)
        fixed_checkpoint_records.append(
            {
                "epoch": int(fixed_epoch),
                "name": fixed_model_name,
                "checkpoint": str(checkpoint_path),
                "state_dict": str(state_dict_path),
                "manifest": str(fixed_manifest_path),
                "val_loss": float(fixed_row["val_loss"]),
                "metric_name": checkpoint_metric,
                "metric_value": float(fixed_row[checkpoint_metric]),
            }
        )
    manifest["fixed_checkpoints"] = fixed_checkpoint_records
    write_json(outdir / "manifest.json", manifest)
    if mask_stats["min_context_count"] <= 0 or mask_stats["min_target_count"] <= 0:
        raise RuntimeError(
            f"{model_name}: mask coverage incomplete; "
            f"min_context={mask_stats['min_context_count']} min_target={mask_stats['min_target_count']}"
        )
    print(f"[OK] completed {model_name} under {outdir}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--variant", required=True, help="Matrix ID or LeJEPA v8 variant/model name")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--resume-state-dict", default=None)
    parser.add_argument("--resume-metrics", default=None)
    parser.add_argument("--resume-source-last-epoch", type=int, default=None)
    parser.add_argument("--preserve-resume-checkpoint", action="store_true")
    parser.add_argument("--smoke-limit-samples", type=int, default=None)
    parser.add_argument("--smoke-limit-genes", type=int, default=None)
    parser.add_argument("--preflight-pathways-only", action="store_true", help="Resolve and validate pathway GMT modules, then exit.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve config/model name and exit without loading expression matrices.")
    args = parser.parse_args()

    if args.dry_run:
        cfg = read_config(args.config)
        _, variant_cfg = resolve_variant(cfg, args.variant)
        flags = objective_flags(variant_cfg)
        if args.dataset not in cfg["datasets"]:
            raise ValueError(f"Unknown dataset {args.dataset!r}; expected {sorted(cfg['datasets'])}")
        training_cfg = effective_training_cfg(cfg["training"], variant_cfg, args)
        dataset_cfg = cfg["datasets"][args.dataset]
        output_root = Path(args.output_root or cfg["output_root"]).resolve()
        dataset_prefix = str(dataset_cfg.get("name_prefix", "")).strip("_")
        model_name = variant_cfg.get("model_name")
        if not model_name:
            model_name = f"{dataset_prefix}_{variant_cfg['name']}" if dataset_prefix else str(variant_cfg["name"])
        model_config = {
            **dict(cfg["model"]),
            **dict(variant_cfg.get("model_overrides", {})),
            "architecture": str(variant_cfg.get("architecture", cfg["model"].get("architecture", "shared_encoder"))),
        }
        lr = variant_cfg.get("lr")
        if lr is None:
            lr_by_objective = training_cfg.get("lr_by_objective", {})
            lr = lr_by_objective.get(variant_cfg.get("objective"), training_cfg.get("lr", 0.0001))
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "variant": variant_cfg["name"],
                    "evidence_status": variant_cfg.get("evidence_status"),
                    "model_name": model_name,
                    "output_dir": str(output_root / model_name),
                    "model_config": model_config,
                    "training_config": training_cfg,
                    "loss_config": effective_loss_cfg(cfg["loss"], variant_cfg),
                    "learning_rate": float(lr),
                    "checkpoint_selection": f"best_pretraining_{str(training_cfg.get('checkpoint_metric', training_cfg.get('monitor', 'val_loss')))}",
                    "checkpoint_metric": str(training_cfg.get("checkpoint_metric", training_cfg.get("monitor", "val_loss"))),
                    "checkpoint_min_epoch": int(training_cfg.get("checkpoint_min_epoch", 1)),
                    "mask_strategy": variant_cfg.get("mask_strategy"),
                    "objective": str(variant_cfg.get("objective", "sigreg")),
                    "objective_description": variant_cfg.get("objective_description"),
                    **flags,
                },
                indent=2,
            )
        )
        return 0
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
