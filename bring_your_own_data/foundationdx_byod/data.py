"""Expression alignment, leakage-safe scaling, and outcome preparation."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .resources import resource_root

ENSEMBL_RE = re.compile(r"^ENSG[0-9]+(?:\.[0-9]+)?(?:_PAR_Y)?$")


@dataclass
class AlignedExpression:
    sample_ids: list[str]
    values: np.ndarray
    present_mask: np.ndarray
    alignment: pd.DataFrame
    audit: dict[str, Any]


@dataclass
class PreparedTargets:
    sample_ids: list[str]
    values: np.ndarray
    raw_values: np.ndarray
    groups: np.ndarray | None
    metadata: dict[str, Any]

    @property
    def event(self) -> np.ndarray:
        if self.metadata.get("task_type") != "survival":
            raise AttributeError("event is only defined for survival targets")
        return self.raw_values[:, 0].astype(np.int64, copy=False)

    @property
    def time(self) -> np.ndarray:
        if self.metadata.get("task_type") != "survival":
            raise AttributeError("time is only defined for survival targets")
        return self.raw_values[:, 1]


def _separator(path: str | Path) -> str:
    name = Path(path).name.lower()
    if name.endswith((".tsv", ".tsv.gz", ".tab", ".tab.gz", ".txt", ".txt.gz")):
        return "\t"
    if name.endswith((".csv", ".csv.gz")):
        return ","
    raise ValueError(f"Expression/outcome table must be CSV or TSV: {path}")


def _open_text(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _validated_header(path: str | Path) -> tuple[list[str], str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    separator = _separator(path)
    with _open_text(path) as handle:
        try:
            header = next(csv.reader(handle, delimiter=separator))
        except StopIteration as error:
            raise ValueError(f"Table is empty: {path}") from error
    if not header or any(not str(value).strip() for value in header):
        raise ValueError(f"Table contains a blank column name: {path}")
    duplicates = sorted(value for value, count in Counter(header).items() if count > 1)
    if duplicates:
        raise ValueError(f"Table contains duplicate column headers: {duplicates[:10]}")
    return header, separator


def _normalise_ensembl(value: str) -> str:
    result = str(value).strip()
    # GENCODE commonly places _PAR_Y after the version. Iteration also handles
    # unusual sources that reverse those two suffixes.
    previous = None
    while previous != result:
        previous = result
        result = re.sub(r"_PAR_Y$", "", result)
        result = re.sub(r"\.[0-9]+$", "", result)
    return result


def _load_mapping(path: str | Path, verify_paper_mapping: bool) -> tuple[dict[str, str], dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            "Ensembl inputs require the authorized mapping. Set FOUNDATIONDX_ENSEMBL_MAPPING "
            "to the path of your ensembl_to_symbol.csv."
        )
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if verify_paper_mapping:
        provenance = resource_root() / "assets/mappings/ensembl_to_symbol.provenance.json"
        expected = json.loads(provenance.read_text(encoding="utf-8"))["compact_mapping_sha256"]
        if digest != expected:
            raise ValueError(f"Ensembl mapping SHA-256 differs from the paper reference: {path}")
    frame = pd.read_csv(io.BytesIO(data), dtype=str)
    if not {"ensembl_id", "gene_symbol"}.issubset(frame.columns):
        raise ValueError(f"Mapping must contain ensembl_id and gene_symbol: {path}")
    frame = frame.loc[:, ["ensembl_id", "gene_symbol"]].dropna()
    frame["ensembl_id"] = frame["ensembl_id"].map(_normalise_ensembl)
    frame["gene_symbol"] = frame["gene_symbol"].astype(str).str.strip()
    frame = frame[(frame["ensembl_id"] != "") & (frame["gene_symbol"] != "")].drop_duplicates()
    candidates = frame.groupby("ensembl_id", sort=True)["gene_symbol"].agg(lambda values: sorted(set(values)))
    ambiguous = sorted(identifier for identifier, symbols in candidates.items() if len(symbols) != 1)
    mapping = {
        str(identifier): str(symbols[0])
        for identifier, symbols in candidates.items()
        if len(symbols) == 1
    }
    return mapping, {
        "mapping_path": str(path.resolve()),
        "mapping_sha256": digest,
        "n_mapping_rows": int(len(frame)),
        "n_unambiguous_mapping_ids": int(len(mapping)),
        "n_ambiguous_mapping_ids": int(len(ambiguous)),
        "ambiguous_mapping_ids": ambiguous,
        "normalization": "strip_numeric_version_and_PAR_Y",
    }


def _detect_gene_id_type(columns: list[str], requested: str) -> str:
    matches = [bool(ENSEMBL_RE.fullmatch(str(column).strip())) for column in columns]
    if requested == "auto":
        if all(matches):
            return "ensembl"
        if not any(matches):
            return "symbol"
        raise ValueError("Mixed Ensembl and gene-symbol expression headers are not supported")
    if requested == "ensembl" and not all(matches):
        bad = [column for column, matched in zip(columns, matches) if not matched][:10]
        raise ValueError(f"gene_id_type='ensembl' but non-Ensembl headers were found: {bad}")
    if requested == "symbol" and any(matches):
        bad = [column for column, matched in zip(columns, matches) if matched][:10]
        raise ValueError(f"gene_id_type='symbol' but Ensembl headers were found: {bad}")
    return requested


def read_and_align_expression(
    source: str | Path,
    sample_id_column: str,
    gene_id_type: str,
    gene_order: list[str],
    mapping_path: str | Path | None,
    warn_overlap_fraction: float = 0.8,
    min_overlap_fraction: float = 0.2,
    min_overlap_genes: int = 1000,
    allow_low_overlap: bool = False,
    cohort: str = "training",
    *,
    verify_paper_mapping: bool = False,
) -> AlignedExpression:
    """Read a samples-by-genes table and align it to an exact model order.

    Returned values remain in the declared source coordinates. Missing model
    genes are NaN so they cannot accidentally be interpreted as raw zero.
    Duplicate mapped symbols are averaged before any input-scale transform.
    """

    if not gene_order or len(set(gene_order)) != len(gene_order):
        raise ValueError("Model gene order must be non-empty and unique")
    if not (0 <= min_overlap_fraction <= warn_overlap_fraction <= 1):
        raise ValueError("Require 0 <= min_overlap_fraction <= warn_overlap_fraction <= 1")
    if int(min_overlap_genes) < 1:
        raise ValueError("min_overlap_genes must be positive")
    header, separator = _validated_header(source)
    if sample_id_column not in header:
        raise ValueError(f"Sample-ID column {sample_id_column!r} is absent from {source}")
    source_genes = [column for column in header if column != sample_id_column]
    if not source_genes:
        raise ValueError("Expression table contains no gene columns")
    resolved_type = _detect_gene_id_type(source_genes, gene_id_type)

    frame = pd.read_csv(source, sep=separator, dtype={sample_id_column: str})
    sample_series = frame[sample_id_column]
    if sample_series.isna().any() or sample_series.astype(str).str.strip().eq("").any():
        raise ValueError(f"{cohort} expression contains blank sample IDs")
    sample_ids = sample_series.astype(str).str.strip().tolist()
    if len(sample_ids) != len(set(sample_ids)):
        duplicates = sorted(pd.Series(sample_ids)[pd.Series(sample_ids).duplicated(False)].unique())[:10]
        raise ValueError(f"{cohort} expression contains duplicate sample IDs: {duplicates}")
    numeric = frame[source_genes].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{cohort} expression contains NaN or infinite values")

    mapping: dict[str, str] = {}
    mapping_audit: dict[str, Any] = {
        "mapping_path": None,
        "n_mapping_rows": 0,
        "n_unambiguous_mapping_ids": 0,
        "n_ambiguous_mapping_ids": 0,
        "ambiguous_mapping_ids": [],
    }
    if resolved_type == "ensembl":
        if mapping_path is None:
            raise ValueError("An Ensembl-to-symbol mapping is required for Ensembl input")
        mapping, mapping_audit = _load_mapping(mapping_path, verify_paper_mapping)

    model_index = {gene: index for index, gene in enumerate(gene_order)}
    canonical: list[str | None] = []
    normalized: list[str] = []
    for source_gene in source_genes:
        if resolved_type == "ensembl":
            identifier = _normalise_ensembl(source_gene)
            normalized.append(identifier)
            canonical.append(mapping.get(identifier))
        else:
            symbol = str(source_gene).strip()
            normalized.append(symbol)
            canonical.append(symbol)

    symbol_positions: dict[str, list[int]] = {}
    for column_index, symbol in enumerate(canonical):
        if symbol is not None:
            symbol_positions.setdefault(symbol, []).append(column_index)

    values = np.full((len(frame), len(gene_order)), np.nan, dtype=np.float64)
    present_mask = np.zeros(len(gene_order), dtype=bool)
    for symbol, positions in symbol_positions.items():
        if symbol not in model_index:
            continue
        target_index = model_index[symbol]
        values[:, target_index] = numeric[:, positions].mean(axis=1, dtype=np.float64)
        present_mask[target_index] = True

    alignment_rows: list[dict[str, Any]] = []
    for source_gene, identifier, symbol in zip(source_genes, normalized, canonical):
        group_size = 0 if symbol is None else len(symbol_positions[symbol])
        present = bool(symbol in model_index) if symbol is not None else False
        unmapped = symbol is None
        ignored = bool(symbol is not None and not present)
        duplicated = group_size > 1
        if unmapped:
            status = "unmapped"
        elif ignored:
            status = "ignored"
        elif duplicated:
            status = "duplicated_present"
        else:
            status = "present"
        alignment_rows.append(
            {
                "cohort": cohort,
                "record_type": "source_gene",
                "source_gene": source_gene,
                "normalized_gene": identifier,
                "mapped_symbol": symbol,
                "model_gene": symbol if present else None,
                "model_index": model_index.get(symbol) if present else None,
                "mapped": not unmapped,
                "unmapped": unmapped,
                "duplicated": duplicated,
                "present": present,
                "ignored": ignored,
                "missing": False,
                "duplicate_group_size": group_size,
                "status": status,
            }
        )
    for index, gene in enumerate(gene_order):
        if present_mask[index]:
            continue
        alignment_rows.append(
            {
                "cohort": cohort,
                "record_type": "model_gene",
                "source_gene": None,
                "normalized_gene": None,
                "mapped_symbol": None,
                "model_gene": gene,
                "model_index": index,
                "mapped": False,
                "unmapped": False,
                "duplicated": False,
                "present": False,
                "ignored": False,
                "missing": True,
                "duplicate_group_size": 0,
                "status": "missing",
            }
        )
    alignment = pd.DataFrame(alignment_rows)

    overlap_genes = int(present_mask.sum())
    overlap_fraction = float(overlap_genes / len(gene_order))
    low = overlap_fraction < float(min_overlap_fraction) or overlap_genes < int(min_overlap_genes)
    if low and not allow_low_overlap:
        raise ValueError(
            f"{cohort} overlap is {overlap_genes}/{len(gene_order)} ({overlap_fraction:.1%}); "
            f"minimums are {min_overlap_genes} genes and {min_overlap_fraction:.1%}. "
            "Set allow_low_overlap=true only after reviewing gene_alignment.csv."
        )
    if overlap_fraction < float(warn_overlap_fraction):
        warnings.warn(
            f"{cohort} has only {overlap_fraction:.1%} model-gene overlap "
            f"({overlap_genes}/{len(gene_order)})",
            UserWarning,
            stacklevel=2,
        )

    duplicate_source_columns = int(sum(max(0, len(positions) - 1) for positions in symbol_positions.values()))
    audit = {
        "cohort": cohort,
        "source": str(Path(source).resolve()),
        "sample_id_column": sample_id_column,
        "requested_gene_id_type": gene_id_type,
        "resolved_gene_id_type": resolved_type,
        "n_samples": int(len(sample_ids)),
        "n_source_gene_columns": int(len(source_genes)),
        "n_unique_mapped_symbols": int(len(symbol_positions)),
        "n_unmapped_source_genes": int(sum(symbol is None for symbol in canonical)),
        "n_duplicate_source_columns_collapsed": duplicate_source_columns,
        "duplicate_policy": "mean_in_declared_source_scale_before_transform",
        "n_model_genes": int(len(gene_order)),
        "n_present_model_genes": overlap_genes,
        "n_missing_model_genes": int(len(gene_order) - overlap_genes),
        "overlap_fraction": overlap_fraction,
        "warn_overlap_fraction": float(warn_overlap_fraction),
        "min_overlap_fraction": float(min_overlap_fraction),
        "min_overlap_genes": int(min_overlap_genes),
        "allow_low_overlap": bool(allow_low_overlap),
        **mapping_audit,
    }
    return AlignedExpression(sample_ids, values, present_mask, alignment, audit)


def transform_input_scale(values: np.ndarray, scale: str) -> np.ndarray:
    """Convert a declared source scale to natural-log model coordinates."""

    result = np.asarray(values, dtype=np.float64).copy()
    finite_or_missing = np.isfinite(result) | np.isnan(result)
    if not finite_or_missing.all() or np.isinf(result).any():
        raise ValueError("Expression contains infinite values")
    present_values = result[~np.isnan(result)]
    if scale in {"tpm", "log1p_tpm", "log2_tpm_plus_1"} and np.any(present_values < 0):
        raise ValueError(f"input.scale={scale!r} requires nonnegative values")
    if scale == "tpm":
        result = np.log1p(result)
    elif scale == "log1p_tpm":
        pass
    elif scale == "log2_tpm_plus_1":
        result *= np.log(2.0)
    elif scale == "log_expression":
        warnings.warn(
            "Using explicitly preprocessed log-expression; cross-platform transfer requires careful validation",
            UserWarning,
            stacklevel=2,
        )
    else:
        raise ValueError(
            "Unsupported or ambiguous input scale. Use tpm, log1p_tpm, log2_tpm_plus_1, or log_expression."
        )
    return result.astype(np.float32)


@dataclass
class ExpressionScaler:
    mean_: np.ndarray | None = None
    var_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    training_present_mask_: np.ndarray | None = None
    constant_mask_: np.ndarray | None = None
    active_mask_: np.ndarray | None = None
    n_samples_seen_: int = 0

    def fit(self, training_values: np.ndarray, training_present_mask: np.ndarray) -> "ExpressionScaler":
        values = np.asarray(training_values, dtype=np.float64)
        present = np.asarray(training_present_mask, dtype=bool)
        if values.ndim != 2 or present.shape != (values.shape[1],):
            raise ValueError("Training values must be [samples,genes] with a matching present mask")
        if values.shape[0] == 0:
            raise ValueError("Cannot fit an expression scaler without training samples")
        if present.any() and not np.isfinite(values[:, present]).all():
            raise ValueError("Training-present genes contain NaN or infinite values")
        mean = np.zeros(values.shape[1], dtype=np.float64)
        variance = np.zeros(values.shape[1], dtype=np.float64)
        mean[present] = values[:, present].mean(axis=0, dtype=np.float64)
        variance[present] = values[:, present].var(axis=0, dtype=np.float64)
        constant = present & (variance == 0.0)
        active = present & ~constant
        scale = np.ones(values.shape[1], dtype=np.float64)
        scale[active] = np.sqrt(variance[active])
        self.mean_ = mean
        self.var_ = variance
        self.scale_ = scale
        self.training_present_mask_ = present.copy()
        self.constant_mask_ = constant
        self.active_mask_ = active
        self.n_samples_seen_ = int(values.shape[0])
        return self

    def _check_fitted(self) -> None:
        if any(
            value is None
            for value in (
                self.mean_,
                self.var_,
                self.scale_,
                self.training_present_mask_,
                self.constant_mask_,
                self.active_mask_,
            )
        ):
            raise RuntimeError("ExpressionScaler is not fitted")

    def transform(self, values: np.ndarray, cohort_present_mask: np.ndarray) -> np.ndarray:
        self._check_fitted()
        array = np.asarray(values, dtype=np.float64)
        cohort_present = np.asarray(cohort_present_mask, dtype=bool)
        assert self.active_mask_ is not None and self.mean_ is not None and self.scale_ is not None
        if array.ndim != 2 or array.shape[1] != len(self.active_mask_):
            raise ValueError("Expression width does not match the fitted scaler")
        if cohort_present.shape != self.active_mask_.shape:
            raise ValueError("Cohort present mask does not match the fitted scaler")
        usable = self.active_mask_ & cohort_present
        if usable.any() and not np.isfinite(array[:, usable]).all():
            raise ValueError("Active cohort genes contain NaN or infinite values")
        result = np.zeros(array.shape, dtype=np.float32)
        result[:, usable] = ((array[:, usable] - self.mean_[usable]) / self.scale_[usable]).astype(np.float32)
        return result

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez_compressed(
                handle,
                mean=np.asarray(self.mean_, dtype=np.float64),
                var=np.asarray(self.var_, dtype=np.float64),
                scale=np.asarray(self.scale_, dtype=np.float64),
                training_present_mask=np.asarray(self.training_present_mask_, dtype=bool),
                constant_mask=np.asarray(self.constant_mask_, dtype=bool),
                active_mask=np.asarray(self.active_mask_, dtype=bool),
                n_samples_seen=np.asarray([self.n_samples_seen_], dtype=np.int64),
            )

    @classmethod
    def load(cls, path: str | Path) -> "ExpressionScaler":
        with np.load(path, allow_pickle=False) as payload:
            scaler = cls(
                mean_=payload["mean"].astype(np.float64),
                var_=payload["var"].astype(np.float64),
                scale_=payload["scale"].astype(np.float64),
                training_present_mask_=payload["training_present_mask"].astype(bool),
                constant_mask_=payload["constant_mask"].astype(bool),
                active_mask_=payload["active_mask"].astype(bool),
                n_samples_seen_=int(payload["n_samples_seen"][0]),
            )
        scaler._check_fitted()
        return scaler

    def audit(self) -> dict[str, Any]:
        self._check_fitted()
        assert self.training_present_mask_ is not None
        assert self.constant_mask_ is not None
        assert self.active_mask_ is not None
        return {
            "standardizer": "per_gene_population_mean_sd",
            "n_samples_seen": int(self.n_samples_seen_),
            "n_genes": int(len(self.training_present_mask_)),
            "n_training_present": int(self.training_present_mask_.sum()),
            "n_constant": int(self.constant_mask_.sum()),
            "n_active": int(self.active_mask_.sum()),
            "neutral_standardized_value": 0.0,
        }


def read_outcomes(source: str | Path, sample_id_column: str) -> pd.DataFrame:
    header, separator = _validated_header(source)
    if sample_id_column not in header:
        raise ValueError(f"Sample-ID column {sample_id_column!r} is absent from {source}")
    frame = pd.read_csv(source, sep=separator, dtype={sample_id_column: str})
    identifiers = frame[sample_id_column]
    if identifiers.isna().any() or identifiers.astype(str).str.strip().eq("").any():
        raise ValueError("Outcome table contains blank sample IDs")
    frame[sample_id_column] = identifiers.astype(str).str.strip()
    if frame[sample_id_column].duplicated().any():
        duplicates = sorted(frame.loc[frame[sample_id_column].duplicated(False), sample_id_column].unique())[:10]
        raise ValueError(f"Outcome table contains duplicate sample IDs: {duplicates}")
    return frame


def _scalar_key(value: Any) -> tuple[str, Any]:
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError("Target values must be finite")
        return ("number", numeric)
    if isinstance(value, str):
        return ("string", value)
    raise ValueError(f"Target value must be string, numeric, or boolean, found {type(value).__name__}")


def _json_scalar(value: Any) -> str | int | float | bool:
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _required_series(outcomes: pd.DataFrame, column: str) -> pd.Series:
    if column not in outcomes.columns:
        raise ValueError(f"Outcome column {column!r} is missing")
    series = outcomes[column]
    if series.isna().any():
        raise ValueError(f"Outcome column {column!r} contains missing values")
    return series


def prepare_targets(
    outcomes: pd.DataFrame,
    task: dict[str, Any],
    sample_id_column: str = "sample_id",
    group_column: str | None = None,
    *,
    training: bool = True,
    fitted_metadata: dict[str, Any] | None = None,
) -> PreparedTargets:
    """Validate and encode one task without leaking held-out target statistics."""

    if sample_id_column not in outcomes.columns:
        raise ValueError(f"Outcome sample-ID column {sample_id_column!r} is missing")
    sample_ids = outcomes[sample_id_column].astype(str).tolist()
    groups: np.ndarray | None = None
    if group_column is not None:
        group_series = _required_series(outcomes, group_column)
        if group_series.astype(str).str.strip().eq("").any():
            raise ValueError(f"Group column {group_column!r} contains blank values")
        groups = group_series.astype(str).to_numpy()

    task_type = str(task["type"])
    columns = task["columns"]
    metadata: dict[str, Any] = {"task_type": task_type, "columns": dict(columns)}

    if task_type == "binary":
        labels = _required_series(outcomes, columns["label"])
        mappings = task["mappings"]
        negative_key = _scalar_key(mappings["negative"])
        positive_key = _scalar_key(mappings["positive"])
        if negative_key == positive_key:
            raise ValueError("Binary negative and positive mappings must differ")
        encoded = []
        for value in labels.tolist():
            key = _scalar_key(value)
            if key == negative_key:
                encoded.append(0)
            elif key == positive_key:
                encoded.append(1)
            else:
                raise ValueError(f"Binary label {value!r} is outside the configured mapping")
        values = np.asarray(encoded, dtype=np.int64)
        if training and len(np.unique(values)) != 2:
            raise ValueError("Binary training outcomes must contain both classes")
        metadata.update(
            {
                "class_order": [_json_scalar(mappings["negative"]), _json_scalar(mappings["positive"])],
                "negative_value": _json_scalar(mappings["negative"]),
                "positive_value": _json_scalar(mappings["positive"]),
            }
        )
        raw = values.copy()

    elif task_type == "multiclass":
        labels = _required_series(outcomes, columns["label"])
        raw_list = labels.tolist()
        keys = [_scalar_key(value) for value in raw_list]
        kinds = {key[0] for key in keys}
        if not kinds.issubset({"number"}) and not kinds.issubset({"string"}):
            raise ValueError("Multiclass labels must be uniformly numeric or uniformly strings")
        configured = task.get("class_order")
        if fitted_metadata is not None:
            order = list(fitted_metadata["class_order"])
        elif configured is not None:
            order = list(configured)
        elif training:
            order = sorted({_json_scalar(value) for value in raw_list})
        else:
            raise ValueError("Non-training multiclass targets require fitted class metadata")
        order_keys = [_scalar_key(value) for value in order]
        if len(set(order_keys)) != len(order_keys):
            raise ValueError("Multiclass class order contains duplicates")
        observed = set(keys)
        expected = set(order_keys)
        if training and observed != expected:
            raise ValueError("Configured multiclass class_order must exactly cover training labels")
        unknown = observed - expected
        if unknown:
            raise ValueError(f"Multiclass labels contain unknown classes: {sorted(map(str, unknown))}")
        lookup = {key: index for index, key in enumerate(order_keys)}
        values = np.asarray([lookup[key] for key in keys], dtype=np.int64)
        if training and len(order) < 2:
            raise ValueError("Multiclass training outcomes require at least two classes")
        metadata["class_order"] = [_json_scalar(value) for value in order]
        raw = np.asarray([_json_scalar(value) for value in raw_list], dtype=object)

    elif task_type == "regression":
        target = pd.to_numeric(_required_series(outcomes, columns["target"]), errors="raise").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(target).all():
            raise ValueError("Regression target must be finite")
        if fitted_metadata is not None:
            median = float(fitted_metadata["target_median"])
            iqr = float(fitted_metadata["target_iqr"])
        elif training:
            median = float(np.median(target))
            q25, q75 = np.percentile(target, [25.0, 75.0])
            iqr = float(q75 - q25)
            if not np.isfinite(iqr) or iqr <= 0:
                iqr = 1.0
        else:
            raise ValueError("Non-training regression targets require fitted target metadata")
        values = ((target - median) / iqr).astype(np.float32)
        raw = target.copy()
        metadata.update({"target_median": median, "target_iqr": iqr, "target_scaling": "median_iqr"})

    elif task_type == "survival":
        event = pd.to_numeric(_required_series(outcomes, columns["event"]), errors="raise").to_numpy(
            dtype=np.float64
        )
        time = pd.to_numeric(_required_series(outcomes, columns["time"]), errors="raise").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(event).all() or not np.isfinite(time).all():
            raise ValueError("Survival event and time must be finite")
        if not np.isin(event, [0.0, 1.0]).all():
            raise ValueError("Survival event must be binary 0/1")
        if np.any(time <= 0):
            raise ValueError("Survival time must be strictly positive")
        if training and len(np.unique(event)) != 2:
            raise ValueError("Survival training outcomes must contain events and censoring")
        raw = np.column_stack([event.astype(np.int64), time])
        values = raw.copy()
        metadata["value_order"] = ["event", "time"]
    else:
        raise ValueError(f"Unsupported task type: {task_type!r}")

    if fitted_metadata is not None and fitted_metadata.get("task_type") not in {None, task_type}:
        raise ValueError("Fitted target metadata belongs to a different task type")
    metadata["group_column"] = group_column
    metadata["n_samples"] = int(len(sample_ids))
    return PreparedTargets(sample_ids, values, raw, groups, metadata)


def target_metadata_json(targets: PreparedTargets) -> str:
    """Return canonical JSON for deployment metadata and reconstruction tests."""

    return json.dumps(targets.metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
