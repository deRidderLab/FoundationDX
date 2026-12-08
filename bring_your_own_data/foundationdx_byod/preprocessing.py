"""Model-specific expression preprocessing, including frozen M1000 statistics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data import ExpressionScaler, transform_input_scale
from .utils import read_json, sha256_file


NATIVE_KIND = "m1000_native_frozen"
LEGACY_KIND = "training_only_per_gene_population_mean_sd"


def preprocessing_kind(entry: dict[str, Any]) -> str:
    kind = entry.get("preprocessing_kind", LEGACY_KIND)
    if kind not in {LEGACY_KIND, NATIVE_KIND}:
        raise ValueError(f"Unsupported preprocessing kind: {kind!r}")
    if entry.get("architecture") == "m1000_axis_ssl" and kind != NATIVE_KIND:
        raise ValueError("M1000 requires native frozen preprocessing")
    return kind


def transform_model_input(values: np.ndarray, scale: str, entry: dict[str, Any]) -> np.ndarray:
    """Preserve legacy arithmetic; native M1000 rounds to FP32 before log1p."""
    if preprocessing_kind(entry) == LEGACY_KIND:
        return transform_input_scale(values, scale)
    result = np.asarray(values, dtype=np.float32).copy()
    if np.isinf(result).any():
        raise ValueError("Expression contains infinite values or overflows float32")
    if scale in {"tpm", "log1p_tpm", "log2_tpm_plus_1"} and np.any(result < 0):
        raise ValueError(f"input.scale={scale!r} requires nonnegative values")
    if scale == "tpm":
        return np.log1p(result).astype(np.float32)
    if scale == "log2_tpm_plus_1":
        return result * np.float32(np.log(2.0))
    if scale == "log1p_tpm":
        return result
    # Reuse the explicit cross-platform warning and validation. For
    # log_expression this is an identity conversion of the FP32 intensities.
    return transform_input_scale(result, scale)


@dataclass
class NativeExpressionScaler:
    """Frozen pretraining mean/std; cohort absence is the only zeroing mask."""

    mean_: np.ndarray
    scale_: np.ndarray
    preprocessing_sha256: str
    gene_order_sha256: str

    def __post_init__(self) -> None:
        self.mean_ = np.array(self.mean_, dtype=np.float64, copy=True)
        self.scale_ = np.array(self.scale_, dtype=np.float64, copy=True)
        if (self.mean_.ndim != 1 or not self.mean_.size or self.scale_.shape != self.mean_.shape
                or not np.isfinite(self.mean_).all() or not np.isfinite(self.scale_).all()
                or np.any(self.scale_ <= 0)):
            raise ValueError("Invalid frozen M1000 pretraining mean/std")
        self.mean_.setflags(write=False)
        self.scale_.setflags(write=False)

    @classmethod
    def from_entry(cls, entry: dict[str, Any]) -> "NativeExpressionScaler":
        path = Path(entry["preprocessing"])
        observed = sha256_file(path)
        if observed != entry["preprocessing_sha256"]:
            raise ValueError("M1000 preprocessing SHA256 mismatch")
        if sha256_file(entry["gene_order"]) != entry["gene_order_sha256"]:
            raise ValueError("M1000 preprocessing gene-order SHA256 mismatch")
        stats = read_json(path)["standardization"]
        scaler = cls(stats["mean"], stats["std"], observed, entry["gene_order_sha256"])
        if len(scaler.mean_) != int(entry["expected_gene_count"]):
            raise ValueError("M1000 preprocessing width does not match the model gene order")
        return scaler

    def transform(self, values: np.ndarray, cohort_present_mask: np.ndarray) -> np.ndarray:
        # Native input is FP32 before the FP64 affine operation.
        array = np.asarray(values, dtype=np.float32).astype(np.float64)
        present = np.asarray(cohort_present_mask, dtype=bool)
        if array.ndim != 2 or array.shape[1] != len(self.mean_) or present.shape != self.mean_.shape:
            raise ValueError("Expression/present-mask width does not match frozen M1000 statistics")
        if not np.isfinite(array[:, present]).all():
            raise ValueError("Present cohort genes contain NaN or infinite values")
        result = np.zeros(array.shape, dtype=np.float32)
        result[:, present] = ((array[:, present] - self.mean_[present]) / self.scale_[present]).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("M1000 normalization produced nonfinite values")
        return result

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez_compressed(
                handle, kind=np.asarray(NATIVE_KIND), mean=self.mean_, scale=self.scale_,
                preprocessing_sha256=np.asarray(self.preprocessing_sha256),
                gene_order_sha256=np.asarray(self.gene_order_sha256),
            )

    @classmethod
    def load(cls, path: str | Path) -> "NativeExpressionScaler":
        with np.load(path, allow_pickle=False) as payload:
            if str(payload["kind"].item()) != NATIVE_KIND:
                raise ValueError("Expected a frozen M1000 scaler")
            return cls(payload["mean"], payload["scale"], str(payload["preprocessing_sha256"].item()),
                       str(payload["gene_order_sha256"].item()))

    def audit(self) -> dict[str, Any]:
        return {
            "standardizer": NATIVE_KIND,
            "statistics_source": "frozen_pretraining",
            "preprocessing_sha256": self.preprocessing_sha256,
            "gene_order_sha256": self.gene_order_sha256,
            "n_genes": len(self.mean_),
            "n_downstream_samples_fit": 0,
            "neutral_standardized_value": 0.0,
            "missing_gene_policy": "current_cohort_absence_only",
            "constant_present_genes": "apply_frozen_statistics",
            "clipping": False,
            "downstream_std_floor": None,
        }


ExpressionPreprocessor = ExpressionScaler | NativeExpressionScaler


def make_expression_scaler(
    entry: dict[str, Any], training_values: np.ndarray, training_present_mask: np.ndarray,
) -> ExpressionPreprocessor:
    if preprocessing_kind(entry) == NATIVE_KIND:
        return NativeExpressionScaler.from_entry(entry)
    return ExpressionScaler().fit(training_values, training_present_mask)


def load_expression_scaler(path: str | Path, entry: dict[str, Any]) -> ExpressionPreprocessor:
    with np.load(path, allow_pickle=False) as payload:
        kind = str(payload["kind"].item()) if "kind" in payload else LEGACY_KIND
    if kind != preprocessing_kind(entry):
        raise ValueError("Deployment scaler kind does not match the model preprocessing contract")
    if kind == LEGACY_KIND:
        return ExpressionScaler.load(path)
    scaler = NativeExpressionScaler.load(path)
    expected = NativeExpressionScaler.from_entry(entry)
    if (scaler.preprocessing_sha256 != expected.preprocessing_sha256
            or scaler.gene_order_sha256 != expected.gene_order_sha256
            or not np.array_equal(scaler.mean_, expected.mean_)
            or not np.array_equal(scaler.scale_, expected.scale_)):
        raise ValueError("Deployment frozen preprocessing differs from the native model assets")
    return scaler


def split_preprocessing_audit(scaler: ExpressionPreprocessor, train_ids: list[str]) -> dict[str, Any]:
    return {
        **scaler.audit(),
        "fit_sample_ids": [] if isinstance(scaler, NativeExpressionScaler) else train_ids,
        "head_training_sample_ids": train_ids,
    }
