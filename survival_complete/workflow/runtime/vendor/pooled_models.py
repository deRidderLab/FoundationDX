from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from common.core import resolve_asset as resolve_path, sha256 as sha256_file


FOUNDATIONDX_ARTIFACT_ROOT = "Pretraining/jepa_d64"
BULKRNABERT_ARTIFACT_ROOT = "Pretraining/bulkrnabert"
BULKFORMER_ARTIFACT_ROOT = "Pretraining/bulkformer"
PRETRAINING_ROOT = "Pretraining"
LOG2_INPUT_POLICY = "log2_zero_fill_no_standardization"
_ADAPTER_CACHE: dict[tuple[str, str, str, str], "FrozenTokenAdapter | FrozenPooledAdapter"] = {}


def _path_inside(path: Path, root: Path, *, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} must be inside authoritative root {root.resolve()}; got {resolved}") from error
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _configured_path(
    config: dict[str, Any],
    key: str,
    *,
    default: Path,
    root: Path,
    label: str,
) -> Path:
    value = config.get(key, str(default))
    return _path_inside(resolve_path(value), root, label=label)


def _configured_path_alias(
    config: dict[str, Any],
    keys: tuple[str, ...],
    *,
    default: Path,
    root: Path,
    label: str,
) -> Path:
    supplied = [key for key in keys if config.get(key) is not None]
    if len(supplied) > 1:
        resolved = {resolve_path(config[key]).resolve() for key in supplied}
        if len(resolved) != 1:
            raise ValueError(f"Conflicting {label} config keys: {supplied}")
    value = config[supplied[0]] if supplied else default
    return _path_inside(resolve_path(value), root, label=label)


def _configured_directory(
    config: dict[str, Any], key: str, *, default: Path, root: Path, label: str
) -> Path:
    path = resolve_path(config.get(key, str(default))).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} must be inside authoritative root {root.resolve()}; got {path}") from error
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def _validate_optional_hashes(config: dict[str, Any], paths: dict[str, Path]) -> dict[str, str]:
    expected = config.get("artifact_sha256", {})
    if expected is not None and not isinstance(expected, dict):
        raise ValueError("artifact_sha256 must be a mapping when provided")
    observed: dict[str, str] = {}
    for key, path in paths.items():
        if "checkpoint" in key or key in {"params", "checkpoint_params"}:
            continue
        digest = sha256_file(path)
        observed[key] = digest
        expected_digest = str((expected or {}).get(key, ""))
        if expected_digest and digest != expected_digest:
            raise RuntimeError(
                f"Locked {key} SHA256 mismatch for {path}: expected {expected_digest}, observed {digest}"
            )
    return observed


def _require_exact_paths(paths: dict[str, Path], expected: dict[str, Path], *, family: str) -> None:
    for key, expected_path in expected.items():
        if paths[key] != expected_path.resolve():
            raise ValueError(
                f"{family} {key} must equal authoritative asset {expected_path.resolve()}; got {paths[key]}"
            )


def _log2_to_log10(expression: np.ndarray) -> np.ndarray:
    """Bridge log2 expression coordinates to log10 without applying another logarithm."""
    values = np.asarray(expression, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("BulkRNABERT aligned input contains non-finite values")
    return (values * np.float32(np.log10(2.0))).astype(np.float32, copy=False)


def _log2_to_ln_with_missing(expression: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bridge log2 to natural-log coordinates and encode aligned missing values as -10."""
    values = np.asarray(expression, dtype=np.float32)
    missing = ~np.isfinite(values)
    converted = values * np.float32(np.log(2.0))
    converted[missing] = np.float32(-10.0)
    if not np.isfinite(converted).all():
        raise ValueError("BulkFormer model input contains non-finite values after missing-gene encoding")
    return converted.astype(np.float32, copy=False), missing


def _validate_pooled_input_policy(config: dict[str, Any], family: str) -> None:
    observed = config.get("input_preprocessing")
    if not isinstance(observed, dict):
        raise ValueError(f"{config.get('id')}: input_preprocessing mapping is required")
    if family == "bulkrnabert":
        expected = {
            "policy": "log2_to_log10_coordinate_no_double_log",
            "input_coordinate": "log2_expression",
            "coordinate_multiplier": float(np.log10(2.0)),
            "apply_log1p": False,
            "standardize": False,
            "missing_gene_fill": 0.0,
        }
    elif family == "bulkformer":
        expected = {
            "policy": "log2_to_natural_log_coordinate_no_double_log",
            "input_coordinate": "log2_expression",
            "coordinate_multiplier": float(np.log(2.0)),
            "apply_log1p": False,
            "standardize": False,
            "missing_gene_fill": -10.0,
        }
    else:
        raise ValueError(f"Unsupported pooled input policy family: {family}")
    if set(observed) != set(expected):
        raise ValueError(f"{config.get('id')}: input_preprocessing must contain exactly {sorted(expected)}")
    for key, value in expected.items():
        actual = observed[key]
        if isinstance(value, float):
            if not np.isclose(float(actual), value, rtol=0.0, atol=1e-15):
                raise ValueError(f"{config.get('id')}: input_preprocessing.{key} must equal {value}; got {actual}")
        elif actual != value:
            raise ValueError(f"{config.get('id')}: input_preprocessing.{key} must equal {value!r}; got {actual!r}")


def _require_config_values(config: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        if key not in config:
            continue
        actual = config[key]
        if isinstance(value, float):
            matches = np.isclose(float(actual), value, rtol=0.0, atol=1e-15)
        else:
            matches = actual == value
        if not matches:
            raise ValueError(f"{config.get('id')}: {key} must equal {value!r}; got {actual!r}")


def _bulkrnabert_symbol_order(
    ensembl_order: list[str], mapping_path: Path
) -> tuple[list[str], dict[str, int]]:
    """Map the checkpoint Ensembl order to symbols without changing token positions."""
    import pandas as pd

    mapping = pd.read_csv(
        mapping_path,
        usecols=["Gene stable ID", "Gene name"],
        dtype=str,
    ).dropna(subset=["Gene stable ID", "Gene name"])
    mapping["Gene stable ID"] = mapping["Gene stable ID"].str.strip().str.split(".", n=1).str[0]
    mapping["Gene name"] = mapping["Gene name"].str.strip()
    mapping = mapping[mapping["Gene name"].ne("")]
    grouped = mapping.groupby("Gene stable ID", sort=False)["Gene name"].agg(
        lambda values: tuple(sorted(set(map(str, values))))
    )
    unambiguous = {gene: symbols[0] for gene, symbols in grouped.items() if len(symbols) == 1}
    symbols = [unambiguous.get(gene, gene) for gene in ensembl_order]
    mapped = sum(gene in unambiguous for gene in ensembl_order)
    mapped_symbols = [symbol for gene, symbol in zip(ensembl_order, symbols) if gene in unambiguous]
    audit = {
        "model_genes": len(ensembl_order),
        "ensembl_ids_mapped_to_symbol": int(mapped),
        "ensembl_ids_unresolved_zero_fill_candidates": int(len(ensembl_order) - mapped),
        "duplicate_mapped_symbols_reused": int(len(mapped_symbols) - len(set(mapped_symbols))),
    }
    return symbols, audit


def validate_input_policy(config: dict[str, Any]) -> str:
    family = str(config.get("family", ""))
    if family in {"bulkrnabert", "bulkformer"}:
        _validate_pooled_input_policy(config, family)
        return str(config["input_preprocessing"]["policy"])
    legacy = {
        "policy": LOG2_INPUT_POLICY,
        "input_coordinate": "log2_expression",
        "apply_log1p": False,
        "standardize": False,
        "missing_gene_fill": 0.0,
    }
    observed = config.get("input_preprocessing")
    if observed != legacy:
        raise ValueError(
            f"{config.get('id', '<unknown model>')}: input_preprocessing must be exactly "
            f"{legacy!r}; got {observed!r}"
        )
    return str(observed["policy"])


def read_gene_order(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        genes = [line.strip() for line in handle if line.strip()]
    if not genes or len(genes) != len(set(genes)):
        raise ValueError(f"Invalid or duplicate model gene order: {path}")
    return genes


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but no GPU is visible; "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
            f"torch.cuda.device_count()={torch.cuda.device_count()}"
        )
    return requested


class FrozenTokenAdapter:
    gene_order: list[str]
    name: str
    representation_kind = "tokens"

    def tokens(self, expression: np.ndarray, *, chunk_size: int, dtype: str = "float16") -> np.ndarray:
        raise NotImplementedError

    def alignment_fill_values(self) -> float | np.ndarray:
        return 0.0

    def preprocessing_audit(self) -> dict[str, Any]:
        return {
            "checkpoint_native_standardization": False,
            "missing_gene_representation_after_preprocessing": 0.0,
        }


class FrozenPooledAdapter:
    gene_order: list[str]
    name: str
    representation_kind = "pooled_features"

    def pooled_features(
        self,
        expression: np.ndarray,
        *,
        chunk_size: int,
        dtype: str = "float32",
    ) -> np.ndarray:
        raise NotImplementedError

    def alignment_fill_values(self) -> float | np.ndarray:
        raise NotImplementedError

    def preprocessing_audit(self) -> dict[str, Any]:
        raise NotImplementedError


class BulkRNABERTAdapter(FrozenPooledAdapter):
    """Frozen TCGA BulkRNABERT layer-4 mean-pooled encoder."""

    encoder_family = "bulkrnabert"
    _EXPECTED_GENES = 19_062
    _EXPECTED_FEATURES = 256
    _MODEL_NAME = "bulk_rna_bert_tcga"

    def __init__(self, config: dict[str, Any], device: str):
        _validate_pooled_input_policy(config, "bulkrnabert")
        _require_config_values(
            config,
            {
                "representation_kind": "pooled_features",
                "expected_genes": self._EXPECTED_GENES,
                "embedding_layer": 4,
                "pooling": "mean_over_gene_tokens",
                "expected_pooled_dim": self._EXPECTED_FEATURES,
                "checkpoint_normalization_factor": 5.547176906585117,
            },
        )
        artifact_root = resolve_path(config.get("artifact_root", BULKRNABERT_ARTIFACT_ROOT)).resolve()
        expected_root = resolve_path(BULKRNABERT_ARTIFACT_ROOT).resolve()
        if artifact_root != expected_root or not artifact_root.is_dir():
            raise ValueError(
                f"BulkRNABERT artifact_root must be the authoritative package {expected_root}; got {artifact_root}"
            )
        pretraining_root = resolve_path(PRETRAINING_ROOT).resolve()
        checkpoint_dir = resolve_path(config.get("checkpoint_dir", artifact_root / "checkpoints")).resolve()
        try:
            checkpoint_dir.relative_to(artifact_root)
        except ValueError as error:
            raise ValueError(
                f"BulkRNABERT checkpoint_dir must be inside {artifact_root}; got {checkpoint_dir}"
            ) from error
        model_name = str(config.get("model_name", self._MODEL_NAME))
        if model_name != self._MODEL_NAME:
            raise ValueError(f"BulkRNABERT model_name must equal {self._MODEL_NAME!r}; got {model_name!r}")
        model_dir = checkpoint_dir / model_name
        model_code_root = _configured_directory(
            config,
            "model_code_root",
            default=artifact_root / "multiomics_open_research",
            root=artifact_root,
            label="BulkRNABERT model-code root",
        )
        if model_code_root != (artifact_root / "multiomics_open_research").resolve():
            raise ValueError("BulkRNABERT model_code_root must be the packaged multiomics_open_research tree")
        paths = {
            "checkpoint_config": _configured_path(
                config,
                "checkpoint_config",
                default=model_dir / "config.json",
                root=artifact_root,
                label="BulkRNABERT checkpoint config",
            ),
            "checkpoint_params": _configured_path(
                config,
                "checkpoint_params",
                default=model_dir / "params.joblib",
                root=artifact_root,
                label="BulkRNABERT checkpoint parameters",
            ),
            "common_gene_list": _configured_path_alias(
                config,
                ("common_gene_list", "gene_order"),
                default=artifact_root / "data" / "bulkrnabert" / "common_gene_id.txt",
                root=artifact_root,
                label="BulkRNABERT common-gene order",
            ),
            "ensembl_symbol_map": _configured_path(
                config,
                "ensembl_symbol_map",
                default=pretraining_root / "autoencoders" / "gene_symbol" / "geneid_symbol107.csv",
                root=pretraining_root,
                label="BulkRNABERT Ensembl-symbol mapping",
            ),
        }
        _require_exact_paths(
            paths,
            {
                "checkpoint_config": model_dir / "config.json",
                "checkpoint_params": model_dir / "params.joblib",
                "common_gene_list": artifact_root / "data" / "bulkrnabert" / "common_gene_id.txt",
                "ensembl_symbol_map": pretraining_root
                / "autoencoders"
                / "gene_symbol"
                / "geneid_symbol107.csv",
            },
            family="BulkRNABERT",
        )
        if paths["checkpoint_config"].parent != model_dir.resolve() or paths["checkpoint_params"].parent != model_dir.resolve():
            raise ValueError(f"BulkRNABERT checkpoint assets must resolve to {model_dir.resolve()}")
        self._artifact_sha256 = _validate_optional_hashes(config, paths)

        self.model_gene_order = read_gene_order(paths["common_gene_list"])
        if len(self.model_gene_order) != self._EXPECTED_GENES:
            raise ValueError(
                f"BulkRNABERT gene order has {len(self.model_gene_order)} genes; expected {self._EXPECTED_GENES}"
            )
        self.gene_order, self._mapping_audit = _bulkrnabert_symbol_order(
            self.model_gene_order, paths["ensembl_symbol_map"]
        )

        if str(artifact_root) not in sys.path:
            sys.path.insert(0, str(artifact_root))
        try:
            import haiku as hk
            import jax
            import jax.numpy as jnp
            from multiomics_open_research.bulk_rna_bert.pretrained import (
                get_bulkrnabert_pretrained_model,
            )
        except ImportError as error:
            raise ImportError(
                "BulkRNABERT requires the packaged code plus the `jax` environment "
                "(jax, haiku, jmp, and joblib)."
            ) from error

        parameters, forward_fn, tokenizer, checkpoint_config = get_bulkrnabert_pretrained_model(
            model_name=model_name,
            embeddings_layers_to_save=(4,),
            checkpoint_directory=str(checkpoint_dir),
        )
        if int(checkpoint_config.n_genes) != self._EXPECTED_GENES:
            raise ValueError(
                f"BulkRNABERT checkpoint expects {checkpoint_config.n_genes} genes; expected {self._EXPECTED_GENES}"
            )
        if int(checkpoint_config.embed_dim) != self._EXPECTED_FEATURES:
            raise ValueError(
                f"BulkRNABERT checkpoint embedding dimension is {checkpoint_config.embed_dim}; "
                f"expected {self._EXPECTED_FEATURES}"
            )
        if bool(checkpoint_config.use_log_normalization) is not True:
            raise ValueError("BulkRNABERT checkpoint must declare its native log10 normalization")

        requested = str(device)
        devices = list(jax.devices())
        if requested.startswith("cuda") or requested == "gpu":
            gpu_devices = [item for item in devices if item.platform == "gpu"]
            if not gpu_devices:
                raise RuntimeError(
                    "BulkRNABERT GPU inference requested but JAX sees no GPU; "
                    f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
                )
            selected_device = gpu_devices[0]
        elif requested == "cpu":
            cpu_devices = [item for item in devices if item.platform == "cpu"]
            if not cpu_devices:
                raise RuntimeError("BulkRNABERT CPU inference requested but JAX sees no CPU device")
            selected_device = cpu_devices[0]
        else:
            selected_device = next((item for item in devices if item.platform == "gpu"), devices[0])

        self._parameters = parameters
        self._forward = hk.transform(forward_fn)
        self._tokenizer = tokenizer
        self._checkpoint_config = checkpoint_config
        self._rng = jax.random.PRNGKey(0)
        self._jax_device = selected_device
        self._jax = jax
        self._jnp = jnp
        self._paths = paths
        self._model_code_root = model_code_root
        self.name = str(config["id"])
        self.device = str(selected_device)

    def pooled_features(
        self,
        expression: np.ndarray,
        *,
        chunk_size: int,
        dtype: str = "float32",
    ) -> np.ndarray:
        values = np.asarray(expression, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self._EXPECTED_GENES:
            raise ValueError(
                f"BulkRNABERT input must have shape (samples, {self._EXPECTED_GENES}); got {values.shape}"
            )
        target_dtype = np.float16 if dtype == "float16" else np.float32
        if len(values) == 0:
            return np.empty((0, self._EXPECTED_FEATURES), dtype=target_dtype)
        chunks: list[np.ndarray] = []
        step = max(1, int(chunk_size))
        for start in range(0, len(values), step):
            checkpoint_coordinate = _log2_to_log10(values[start : start + step])
            token_ids = self._tokenizer.batch_tokenize(checkpoint_coordinate.copy())
            from common.boundary import saturate_expression_token_ids
            token_ids, boundary_audit = saturate_expression_token_ids(token_ids, int(self._checkpoint_config.n_expressions_bins))
            self._boundary_saturated = getattr(self, '_boundary_saturated', 0) + boundary_audit['n_saturated']
            if token_ids.min(initial=0) < 0 or token_ids.max(initial=-1) >= int(
                self._checkpoint_config.n_expressions_bins
            ):
                raise ValueError(
                    "BulkRNABERT checkpoint tokenizer produced an out-of-range expression bin; "
                    f"observed=[{int(token_ids.min())}, {int(token_ids.max())}], "
                    f"expected=0..{int(self._checkpoint_config.n_expressions_bins) - 1}"
                )
            token_ids = self._jax.device_put(
                self._jnp.asarray(token_ids, dtype=self._jnp.int32), self._jax_device
            )
            output = self._forward.apply(self._parameters, self._rng, token_ids)
            pooled = self._jax.device_get(output["embeddings_4"].mean(axis=1))
            pooled_array = np.asarray(pooled, dtype=np.float32)
            if pooled_array.shape != (len(checkpoint_coordinate), self._EXPECTED_FEATURES):
                raise ValueError(f"Unexpected BulkRNABERT pooled shape: {pooled_array.shape}")
            if not np.isfinite(pooled_array).all():
                raise ValueError("BulkRNABERT produced non-finite pooled features")
            chunks.append(pooled_array.astype(target_dtype, copy=False))
        return np.concatenate(chunks, axis=0)

    def alignment_fill_values(self) -> float | np.ndarray:
        return 0.0

    def preprocessing_audit(self) -> dict[str, Any]:
        return {
            "family": "bulkrnabert",
            "representation_kind": self.representation_kind,
            "checkpoint": self._MODEL_NAME,
            "input_coordinate": "log2_expression",
            "coordinate_bridge": "log10_expression=log2_expression*log10(2)",
            "second_log_applied": False,
            "checkpoint_tokenizer_applied": True,
            "upper_boundary_saturation_count": getattr(self, "_boundary_saturated", 0),
            "checkpoint_use_log_normalization_bypassed": True,
            "checkpoint_normalization_factor": float(self._checkpoint_config.normalization_factor),
            "checkpoint_expression_bins": int(self._checkpoint_config.n_expressions_bins),
            "model_gene_identifier": "Ensembl_without_version",
            "alignment_gene_identifier": "gene_symbol_with_unresolved_ensembl_fallback",
            "missing_gene_fill_before_bridge": 0.0,
            "embedding_layer": 4,
            "pooling": "mean_over_all_19062_gene_tokens",
            "pooled_feature_dim": self._EXPECTED_FEATURES,
            "gene_mapping": dict(self._mapping_audit),
            "artifact_paths": {key: str(path) for key, path in self._paths.items()},
            "model_code_root": str(self._model_code_root),
            "artifact_sha256": dict(self._artifact_sha256),
        }


class BulkFormerAdapter(FrozenPooledAdapter):
    """Frozen BulkFormer-147M encoder with official 2,000-gene mean pooling."""

    encoder_family = "bulkformer"
    _EXPECTED_GENES = 20_010
    _EXPECTED_INTERESTED_GENES = 2_000
    _EXPECTED_FEATURES = 643

    def __init__(self, config: dict[str, Any], device: str):
        _validate_pooled_input_policy(config, "bulkformer")
        _require_config_values(
            config,
            {
                "representation_kind": "pooled_features",
                "expected_genes": self._EXPECTED_GENES,
                "expected_selected_genes": self._EXPECTED_INTERESTED_GENES,
                "pooling": "mean_over_interested_gene_tokens",
                "expected_pooled_dim": self._EXPECTED_FEATURES,
                "missing_gene_fill": -10.0,
                "apply_internal_log1p": False,
            },
        )
        artifact_root = resolve_path(config.get("artifact_root", BULKFORMER_ARTIFACT_ROOT)).resolve()
        expected_root = resolve_path(BULKFORMER_ARTIFACT_ROOT).resolve()
        if artifact_root != expected_root or not artifact_root.is_dir():
            raise ValueError(
                f"BulkFormer artifact_root must be the authoritative package {expected_root}; got {artifact_root}"
            )
        paths = {
            "checkpoint": _configured_path(
                config, "checkpoint", default=artifact_root / "model" / "bulkformer_147M.pt",
                root=artifact_root, label="BulkFormer-147M checkpoint",
            ),
            "model_config": _configured_path(
                config, "model_config", default=artifact_root / "model" / "config.py",
                root=artifact_root, label="BulkFormer model config",
            ),
            "model_code": _configured_path(
                config, "model_code", default=artifact_root / "utils" / "BulkFormer.py",
                root=artifact_root, label="BulkFormer implementation",
            ),
            "graph_path": _configured_path_alias(
                config, ("graph_path", "graph"), default=artifact_root / "data" / "G_tcga.pt",
                root=artifact_root, label="BulkFormer graph",
            ),
            "graph_weights_path": _configured_path_alias(
                config, ("graph_weights_path", "graph_weights"), default=artifact_root / "data" / "G_tcga_weight.pt",
                root=artifact_root, label="BulkFormer graph weights",
            ),
            "gene_embedding_path": _configured_path_alias(
                config, ("gene_embedding_path", "gene_embedding"), default=artifact_root / "data" / "esm2_feature_concat.pt",
                root=artifact_root, label="BulkFormer gene embedding",
            ),
            "interested_gene_list": _configured_path_alias(
                config, ("interested_gene_list", "interested_gene_indices"), default=artifact_root / "data" / "interested_gene_list.pt",
                root=artifact_root, label="BulkFormer interested-gene indices",
            ),
            "gene_info_csv": _configured_path_alias(
                config, ("gene_info_csv", "gene_info"), default=artifact_root / "data" / "bulkformer_gene_info.csv",
                root=artifact_root, label="BulkFormer gene information",
            ),
        }
        _require_exact_paths(
            paths,
            {
                "checkpoint": artifact_root / "model" / "bulkformer_147M.pt",
                "model_config": artifact_root / "model" / "config.py",
                "model_code": artifact_root / "utils" / "BulkFormer.py",
                "graph_path": artifact_root / "data" / "G_tcga.pt",
                "graph_weights_path": artifact_root / "data" / "G_tcga_weight.pt",
                "gene_embedding_path": artifact_root / "data" / "esm2_feature_concat.pt",
                "interested_gene_list": artifact_root / "data" / "interested_gene_list.pt",
                "gene_info_csv": artifact_root / "data" / "bulkformer_gene_info.csv",
            },
            family="BulkFormer",
        )
        self._artifact_sha256 = _validate_optional_hashes(config, paths)
        try:
            import pandas as pd
            import torch
            from torch_geometric.typing import SparseTensor
        except ImportError as error:
            raise ImportError(
                "BulkFormer requires the authoritative package plus the `bulkformer` environment "
                "(torch, torch-geometric, performer-pytorch)."
            ) from error

        gene_info = pd.read_csv(paths["gene_info_csv"], usecols=["gene_symbol", "ensg_id"], dtype=str)
        if len(gene_info) != self._EXPECTED_GENES or gene_info["ensg_id"].duplicated().any():
            raise ValueError("BulkFormer gene_info_csv must contain 20,010 unique ordered Ensembl genes")
        self.model_gene_order = gene_info["ensg_id"].astype(str).tolist()
        self.gene_order = gene_info["gene_symbol"].astype(str).tolist()
        duplicate_symbols = int(gene_info["gene_symbol"].duplicated().sum())

        requested = str(device)
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "BulkFormer GPU inference requested but torch sees no GPU; "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
                f"torch.cuda.device_count()={torch.cuda.device_count()}"
            )
        torch_device = torch.device(requested)

        root_text = str(artifact_root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)
        import importlib

        model_config_module = importlib.import_module("model.config")
        bulkformer_module = importlib.import_module("utils.BulkFormer")
        for label, module in {
            "BulkFormer model config": model_config_module,
            "BulkFormer implementation": bulkformer_module,
        }.items():
            module_path = Path(module.__file__).resolve()
            try:
                module_path.relative_to(artifact_root)
            except ValueError as error:
                raise ImportError(f"{label} resolved outside {artifact_root}: {module_path}") from error
        if Path(bulkformer_module.__file__).resolve() != paths["model_code"]:
            raise ImportError(
                f"BulkFormer implementation import mismatch: expected {paths['model_code']}, "
                f"got {Path(bulkformer_module.__file__).resolve()}"
            )

        graph_edges = torch.load(paths["graph_path"], map_location="cpu", weights_only=False)
        graph_weights = torch.load(paths["graph_weights_path"], map_location="cpu", weights_only=False)
        graph = SparseTensor(
            row=graph_edges[1], col=graph_edges[0], value=graph_weights
        ).t().to(torch_device)
        gene_embedding = torch.load(paths["gene_embedding_path"], map_location="cpu", weights_only=False)
        params = dict(model_config_module.model_params)
        if int(params.get("gene_length", -1)) != self._EXPECTED_GENES or int(params.get("dim", -1)) != 640:
            raise ValueError(f"Unexpected BulkFormer-147M model parameters: {params}")
        params["graph"] = graph
        params["gene_emb"] = gene_embedding
        model = bulkformer_module.BulkFormer(**params).to(torch_device)
        checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)
        state = {
            (key[7:] if str(key).startswith("module.") else key): value
            for key, value in checkpoint.items()
        }
        model.load_state_dict(state, strict=True)
        self.model = model.eval()
        self.model.requires_grad_(False)

        interested = torch.load(paths["interested_gene_list"], map_location="cpu", weights_only=False)
        if hasattr(interested, "detach"):
            interested = interested.detach().cpu().numpy()
        interested_idx = np.asarray(interested, dtype=np.int64).reshape(-1)
        if (
            len(interested_idx) != self._EXPECTED_INTERESTED_GENES
            or len(set(interested_idx.tolist())) != self._EXPECTED_INTERESTED_GENES
            or int(interested_idx.min(initial=0)) < 0
            or int(interested_idx.max(initial=-1)) >= self._EXPECTED_GENES
        ):
            raise ValueError("BulkFormer interested_gene_list must contain 2,000 unique in-range indices")
        self._interested_idx = torch.as_tensor(interested_idx, dtype=torch.long, device=torch_device)
        self._torch = torch
        self._device = torch_device
        self.device = str(torch_device)
        self.name = str(config["id"])
        self._paths = paths
        self._duplicate_symbols = duplicate_symbols
        self._last_missing_audit: dict[str, Any] | None = None

    def pooled_features(
        self,
        expression: np.ndarray,
        *,
        chunk_size: int,
        dtype: str = "float32",
    ) -> np.ndarray:
        values = np.asarray(expression, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self._EXPECTED_GENES:
            raise ValueError(
                f"BulkFormer input must have shape (samples, {self._EXPECTED_GENES}); got {values.shape}"
            )
        target_dtype = np.float16 if dtype == "float16" else np.float32
        if len(values) == 0:
            return np.empty((0, self._EXPECTED_FEATURES), dtype=target_dtype)
        model_values, missing = _log2_to_ln_with_missing(values)
        missing_by_sample = missing.sum(axis=1)
        unique_missing, samples_per_missing_count = np.unique(
            missing_by_sample, return_counts=True
        )
        self._last_missing_audit = {
            "minimum_missing_genes_per_sample": int(missing_by_sample.min()),
            "maximum_missing_genes_per_sample": int(missing_by_sample.max()),
            "minimum_observed_genes_per_sample": int(
                self._EXPECTED_GENES - missing_by_sample.max()
            ),
            "maximum_observed_genes_per_sample": int(
                self._EXPECTED_GENES - missing_by_sample.min()
            ),
            "mask_fraction_minimum": float(missing_by_sample.min() / self._EXPECTED_GENES),
            "mask_fraction_maximum": float(missing_by_sample.max() / self._EXPECTED_GENES),
            "sample_counts_by_missing_gene_count": {
                str(int(count)): int(samples)
                for count, samples in zip(unique_missing, samples_per_missing_count)
            },
        }
        torch = self._torch
        pooled_output = np.empty((len(model_values), self._EXPECTED_FEATURES), dtype=np.float32)
        step = max(1, int(chunk_size))
        use_autocast = self._device.type == "cuda"
        with torch.no_grad(), torch.amp.autocast("cuda" if use_autocast else "cpu", enabled=use_autocast):
            for missing_count in unique_missing:
                sample_indices = np.flatnonzero(missing_by_sample == missing_count)
                mask_prob = float(missing_count / self._EXPECTED_GENES)
                for start in range(0, len(sample_indices), step):
                    selected = sample_indices[start : start + step]
                    batch = torch.as_tensor(
                        model_values[selected], dtype=torch.float32, device=self._device
                    )
                    tokens = self.model(batch, mask_prob=mask_prob, output_expr=False)
                    if tuple(tokens.shape[1:]) != (self._EXPECTED_GENES, self._EXPECTED_FEATURES):
                        raise ValueError(f"Unexpected BulkFormer token shape: {tuple(tokens.shape)}")
                    pooled = tokens.index_select(1, self._interested_idx).mean(dim=1)
                    pooled_array = pooled.detach().float().cpu().numpy()
                    if not np.isfinite(pooled_array).all():
                        raise ValueError("BulkFormer produced non-finite pooled features")
                    pooled_output[selected] = pooled_array
        return pooled_output.astype(target_dtype, copy=False)

    def alignment_fill_values(self) -> float | np.ndarray:
        # NaN preserves a distinguishable missing-gene mask until the log2->ln bridge.
        return float("nan")

    def preprocessing_audit(self) -> dict[str, Any]:
        return {
            "family": "bulkformer",
            "representation_kind": self.representation_kind,
            "checkpoint": "bulkformer_147M.pt",
            "input_coordinate": "log2_expression",
            "coordinate_bridge": "ln_expression=log2_expression*ln(2)",
            "second_log_applied": False,
            "internal_log1p_applied": False,
            "model_gene_identifier": "Ensembl_without_version",
            "alignment_gene_identifier": "gene_symbol",
            "model_genes": self._EXPECTED_GENES,
            "duplicate_gene_symbols_reused": self._duplicate_symbols,
            "missing_gene_fill_after_bridge": -10.0,
            "mask_fraction_policy": "missing_genes_divided_by_20010",
            "last_input_missing_gene_audit": self._last_missing_audit,
            "pooling": "mean_over_official_interested_gene_list",
            "interested_gene_count": self._EXPECTED_INTERESTED_GENES,
            "pooled_feature_dim": self._EXPECTED_FEATURES,
            "artifact_paths": {key: str(path) for key, path in self._paths.items()},
            "artifact_sha256": dict(self._artifact_sha256),
        }


class FoundationDXAdapter(FrozenTokenAdapter):
    def __init__(self, config: dict[str, Any], device: str):
        import torch

        self._input_policy = validate_input_policy(config)

        if not config.get("artifact_root"):
            raise ValueError("FoundationDX artifact_root is required")
        artifact_root = resolve_path(config["artifact_root"]).resolve()
        expected_artifact_root = resolve_path(FOUNDATIONDX_ARTIFACT_ROOT).resolve()
        if artifact_root != expected_artifact_root:
            raise ValueError(
                "FoundationDX artifact_root must be the locked standalone package "
                f"{expected_artifact_root}; got {artifact_root}"
            )
        if not artifact_root.is_dir():
            raise FileNotFoundError(f"Packaged FoundationDX artifact root is missing: {artifact_root}")

        packaged_paths = {
            key: resolve_path(config[key]).resolve()
            for key in ("model_py", "checkpoint", "manifest", "gene_order")
        }
        for key, path in packaged_paths.items():
            try:
                path.relative_to(artifact_root)
            except ValueError as error:
                raise ValueError(
                    f"FoundationDX {key} must be inside the locked packaged artifact root "
                    f"{artifact_root}; got {path}"
                ) from error
            if not path.is_file():
                raise FileNotFoundError(path)
        expected_hashes = config.get("artifact_sha256")
        if not isinstance(expected_hashes, dict):
            raise ValueError("FoundationDX artifact_sha256 mapping is required")
        for key, path in packaged_paths.items():
            if key == "checkpoint":
                continue
            expected_hash = str(expected_hashes.get(key, ""))
            observed_hash = sha256_file(path)
            if observed_hash != expected_hash:
                raise RuntimeError(
                    f"Locked FoundationDX {key} SHA256 mismatch for {path}: "
                    f"expected {expected_hash}, observed {observed_hash}"
                )
        model_py = packaged_paths["model_py"]
        checkpoint = packaged_paths["checkpoint"]
        manifest = packaged_paths["manifest"]
        gene_order_path = packaged_paths["gene_order"]
        module_name = "survival_extended_foundationdx_model"
        spec = importlib.util.spec_from_file_location(module_name, model_py)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import {model_py}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        if not hasattr(module, "load_for_inference"):
            raise AttributeError(f"{model_py} does not expose load_for_inference")
        self.model = module.load_for_inference(str(checkpoint), str(manifest)).to(device).eval()
        self.model.requires_grad_(False)
        self.gene_order = read_gene_order(gene_order_path)
        expected = int(getattr(self.model, "n_genes"))
        if len(self.gene_order) != expected:
            raise ValueError(f"FoundationDX gene order has {len(self.gene_order)} genes; model expects {expected}")
        self.device = device
        self.name = str(config["id"])
        self._torch = torch

    def tokens(self, expression: np.ndarray, *, chunk_size: int, dtype: str = "float16") -> np.ndarray:
        torch = self._torch
        outputs = []
        output_dtype = torch.float16 if dtype == "float16" else torch.float32
        with torch.no_grad():
            for start in range(0, len(expression), max(1, int(chunk_size))):
                raw_batch = np.asarray(expression[start : start + chunk_size], dtype=np.float32)
                model_batch = raw_batch
                if not np.isfinite(model_batch).all():
                    raise ValueError("FoundationDX model input contains non-finite values")
                batch = torch.as_tensor(model_batch, dtype=torch.float32, device=self.device)
                output = self.model.encode_tokens(batch, gene_idx=None)
                outputs.append(output.detach().cpu().to(output_dtype).numpy())
        return np.concatenate(outputs, axis=0)

    def alignment_fill_values(self) -> float | np.ndarray:
        return 0.0

    def preprocessing_audit(self) -> dict[str, Any]:
        return {
            "policy": LOG2_INPUT_POLICY,
            "checkpoint_native_standardization": False,
            "input_coordinate": "log2_expression",
            "apply_log1p": False,
            "standardize": False,
            "n_genes": len(self.gene_order),
            "missing_gene_fill": 0.0,
            "packaged_checkpoint_mean_std_loaded": False,
            "packaged_checkpoint_mean_std_applied": False,
            "packaged_checkpoint_mean_std_hash_validated": False,
            "clipping": None,
        }


class SetTransformerAdapter(FrozenTokenAdapter):
    def __init__(self, config: dict[str, Any], device: str):
        import torch
        import torch.nn as nn

        self._input_policy = validate_input_policy(config)

        class MAB(nn.Module):
            def __init__(self, d_model: int, n_heads: int):
                super().__init__()
                self.mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
                self.ln1 = nn.LayerNorm(d_model)
                self.ff = nn.Sequential(
                    nn.Linear(d_model, 4 * d_model),
                    nn.GELU(),
                    nn.Linear(4 * d_model, d_model),
                )
                self.ln2 = nn.LayerNorm(d_model)

            def forward(self, query, key):
                attended, _ = self.mha(query, key, key)
                value = self.ln1(query + attended)
                return self.ln2(value + self.ff(value))

        class ISAB(nn.Module):
            def __init__(self, d_model: int, n_heads: int, n_inducing: int):
                super().__init__()
                self.I = nn.Parameter(torch.randn(n_inducing, d_model) / d_model**0.5)
                self.mab1 = MAB(d_model, n_heads)
                self.mab2 = MAB(d_model, n_heads)

            def forward(self, value):
                inducing = self.I.unsqueeze(0).expand(value.size(0), -1, -1)
                return self.mab2(value, self.mab1(inducing, value))

        class PMA(nn.Module):
            def __init__(self, d_model: int, n_heads: int):
                super().__init__()
                self.S = nn.Parameter(torch.randn(1, d_model) / d_model**0.5)
                self.mab = MAB(d_model, n_heads)

            def forward(self, value):
                seed = self.S.unsqueeze(0).expand(value.size(0), -1, -1)
                return self.mab(seed, value)

        class Encoder(nn.Module):
            def __init__(self, n_genes: int, d_model: int, n_heads: int, n_layers: int, n_inducing: int):
                super().__init__()
                self.n_genes = n_genes
                self.d_model = d_model
                self.gene_emb = nn.Embedding(n_genes, d_model)
                self.value_proj = nn.Linear(1, d_model)
                self.isabs = nn.ModuleList([ISAB(d_model, n_heads, n_inducing) for _ in range(n_layers)])
                self.pma = PMA(d_model, n_heads)

            def tokens(self, value):
                index = torch.arange(self.n_genes, device=value.device).unsqueeze(0).expand(value.size(0), -1)
                hidden = self.gene_emb(index) + self.value_proj(value.unsqueeze(-1))
                for block in self.isabs:
                    hidden = block(hidden)
                return hidden

        checkpoint = resolve_path(config["checkpoint"])
        gene_order_path = resolve_path(config["gene_order"])
        paths = {
            "checkpoint": checkpoint,
            "gene_order": gene_order_path,
        }
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        expected_hashes = config.get("artifact_sha256")
        if not isinstance(expected_hashes, dict):
            raise ValueError("Transformer artifact_sha256 mapping is required")
        for key_name, path in paths.items():
            if key_name == "checkpoint":
                continue
            expected_hash = str(expected_hashes.get(key_name, ""))
            observed_hash = sha256_file(path)
            if observed_hash != expected_hash:
                raise RuntimeError(
                    f"Locked Transformer {key_name} SHA256 mismatch for {path}: "
                    f"expected {expected_hash}, observed {observed_hash}"
                )
        loaded = torch.load(checkpoint, map_location=torch.device("cpu"))
        state = loaded.get("state_dict", loaded)
        key = "encoder.gene_emb.weight"
        if key not in state:
            raise KeyError(f"Expected {key} in {checkpoint}")
        n_genes, d_model = map(int, state[key].shape)
        layer_ids = {name.split(".")[2] for name in state if name.startswith("encoder.isabs.") and name.endswith(".I")}
        n_layers = len(layer_ids)
        n_inducing = int(state["encoder.isabs.0.I"].shape[0])
        encoder = Encoder(n_genes, d_model, int(config.get("n_heads", 4)), n_layers, n_inducing)
        encoder_state = {name.replace("encoder.", "", 1): value for name, value in state.items() if name.startswith("encoder.")}
        encoder.load_state_dict(encoder_state, strict=True)
        self.encoder = encoder.to(device).eval()
        self.gene_order = read_gene_order(gene_order_path)
        if len(self.gene_order) != n_genes:
            raise ValueError(f"Transformer gene order has {len(self.gene_order)} genes; checkpoint expects {n_genes}")
        self.device = device
        self.name = str(config["id"])
        self._torch = torch

    def tokens(self, expression: np.ndarray, *, chunk_size: int, dtype: str = "float16") -> np.ndarray:
        torch = self._torch
        outputs = []
        output_dtype = torch.float16 if dtype == "float16" else torch.float32
        with torch.no_grad():
            for start in range(0, len(expression), max(1, int(chunk_size))):
                raw_batch = np.asarray(expression[start : start + chunk_size], dtype=np.float32)
                model_batch = raw_batch
                if not np.isfinite(model_batch).all():
                    raise ValueError("Transformer model input contains non-finite values")
                batch = torch.as_tensor(model_batch, dtype=torch.float32, device=self.device)
                outputs.append(self.encoder.tokens(batch).detach().cpu().to(output_dtype).numpy())
        return np.concatenate(outputs, axis=0)

    def alignment_fill_values(self) -> float | np.ndarray:
        return 0.0

    def preprocessing_audit(self) -> dict[str, Any]:
        return {
            "policy": LOG2_INPUT_POLICY,
            "checkpoint_native_standardization": False,
            "input_coordinate": "log2_expression",
            "n_genes": len(self.gene_order),
            "missing_gene_fill": 0.0,
            "packaged_train_mean_std_loaded": False,
            "packaged_train_mean_std_applied": False,
            "packaged_train_mean_std_hash_validated": False,
            "clipping": None,
        }


def _adapter_cache_key(config: dict[str, Any], device: str) -> tuple[str, str, str, str]:
    return (
        str(config.get("family", "")),
        str(config.get("id", "")),
        str(device),
        json.dumps(config, sort_keys=True, separators=(",", ":"), default=str),
    )


def load_frozen_adapter(
    config: dict[str, Any], device: str
) -> FrozenTokenAdapter | FrozenPooledAdapter:
    """Load each immutable encoder at most once per process and effective config."""
    key = _adapter_cache_key(config, device)
    cached = _ADAPTER_CACHE.get(key)
    if cached is not None:
        return cached
    family = config["family"]
    if family == "foundationdx":
        adapter: FrozenTokenAdapter | FrozenPooledAdapter = FoundationDXAdapter(config, device)
    elif family == "set_transformer_masked":
        adapter = SetTransformerAdapter(config, device)
    elif family == "bulkrnabert":
        adapter = BulkRNABERTAdapter(config, device)
    elif family == "bulkformer":
        adapter = BulkFormerAdapter(config, device)
    else:
        raise ValueError(f"Unsupported frozen encoder family: {family}")
    _ADAPTER_CACHE[key] = adapter
    return adapter


def load_token_adapter(config: dict[str, Any], device: str) -> FrozenTokenAdapter:
    adapter = load_frozen_adapter(config, device)
    if adapter.representation_kind != "tokens" or not isinstance(adapter, FrozenTokenAdapter):
        raise ValueError(f"{config.get('id')}: expected token adapter, got {adapter.representation_kind}")
    return adapter


def load_pooled_adapter(config: dict[str, Any], device: str) -> FrozenPooledAdapter:
    adapter = load_frozen_adapter(config, device)
    if adapter.representation_kind != "pooled_features" or not isinstance(adapter, FrozenPooledAdapter):
        raise ValueError(f"{config.get('id')}: expected pooled adapter, got {adapter.representation_kind}")
    return adapter
