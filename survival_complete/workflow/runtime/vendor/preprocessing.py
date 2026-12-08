from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


CLINICAL_COLUMNS = (
    "sample_id",
    "patient_id",
    "dataset_id",
    "endpoint",
    "event",
    "time_months",
)
OPTIONAL_CLINICAL_METADATA_COLUMNS = ("analysis_variant", "source")


@dataclass(frozen=True)
class PreparedTask:
    expression: pd.DataFrame
    clinical: pd.DataFrame
    genes: tuple[str, ...]
    analysis_variant: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class LodoUnit:
    endpoint: str
    heldout_dataset: str
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    train_events: int
    test_events: int
    train_permissible_pairs: int
    test_permissible_pairs: int


def normalize_sample_id(value: Any) -> str:
    return str(value).strip()


def permissible_pairs(time: Iterable[float], event: Iterable[int]) -> int:
    time_array = np.asarray(list(time), dtype=float)
    event_array = np.asarray(list(event), dtype=int)
    total = 0
    for i in range(len(time_array)):
        for j in range(i + 1, len(time_array)):
            if time_array[i] == time_array[j]:
                total += int(event_array[i] != event_array[j])
            elif time_array[i] < time_array[j]:
                total += int(event_array[i] == 1)
            else:
                total += int(event_array[j] == 1)
    return total


def load_prepared_task(
    prepared_dir: str | Path,
    *,
    analysis_variant: str | None = None,
    source: str | None = None,
) -> PreparedTask:
    """Load a prepared task and optionally select clinical metadata variants.

    Older melanoma/colon artifacts do not need either optional column and keep
    their historical pooled behavior.  New multi-variant artifacts can be
    filtered before uniqueness and outcome validation without duplicating the
    expression matrix.
    """

    prepared_dir = Path(prepared_dir)
    expression_path = prepared_dir / "expression.csv.gz"
    clinical_path = prepared_dir / "clinical.csv"
    variant_path = (
        prepared_dir / "clinical_variants" / f"{str(analysis_variant).strip()}.csv"
        if analysis_variant is not None
        else None
    )
    if variant_path is not None and variant_path.is_file():
        clinical_path = variant_path
    if not expression_path.is_file() or not clinical_path.is_file():
        raise FileNotFoundError(
            f"Prepared task is incomplete at {prepared_dir}; expected expression.csv.gz and clinical.csv"
        )
    expression = pd.read_csv(expression_path)
    clinical = pd.read_csv(clinical_path)
    if analysis_variant is not None and "analysis_variant" not in clinical.columns:
        requested_variant = str(analysis_variant).strip()
        if clinical_path == prepared_dir / "clinical.csv" and requested_variant != "primary":
            raise ValueError(
                f"{prepared_dir} has no clinical file or metadata for analysis variant "
                f"{requested_variant!r}"
            )
        clinical["analysis_variant"] = requested_variant
    missing = [name for name in CLINICAL_COLUMNS if name not in clinical.columns]
    if missing:
        raise ValueError(f"{clinical_path} is missing required columns: {missing}")
    if "sample_id" not in expression.columns:
        raise ValueError(f"{expression_path} must begin with sample_id")
    selectors = {"analysis_variant": analysis_variant, "source": source}
    for column in OPTIONAL_CLINICAL_METADATA_COLUMNS:
        if column in clinical.columns:
            clinical[column] = clinical[column].astype("string").str.strip()
        requested = selectors[column]
        if requested is None:
            continue
        if column not in clinical.columns:
            raise ValueError(
                f"{clinical_path} does not contain requested clinical metadata column {column!r}"
            )
        requested_value = str(requested).strip()
        if not requested_value:
            raise ValueError(f"Requested clinical metadata selector {column!r} is empty")
        clinical = clinical.loc[clinical[column].eq(requested_value)].copy()
        if clinical.empty:
            raise ValueError(
                f"{clinical_path} has no rows with {column}={requested_value!r}"
            )
    expression["sample_id"] = expression["sample_id"].map(normalize_sample_id)
    clinical["sample_id"] = clinical["sample_id"].map(normalize_sample_id)
    clinical["patient_id"] = clinical["patient_id"].map(normalize_sample_id)
    clinical["event"] = pd.to_numeric(clinical["event"], errors="coerce")
    clinical["time_months"] = pd.to_numeric(clinical["time_months"], errors="coerce")
    if expression["sample_id"].duplicated().any():
        raise ValueError("Prepared expression contains duplicate sample_id values")
    if clinical.duplicated(["sample_id", "endpoint"]).any():
        raise ValueError("Prepared clinical contains duplicate sample_id/endpoint rows")
    if not clinical["event"].dropna().isin([0, 1]).all():
        raise ValueError("Prepared event values must be binary")
    invalid_time = clinical["time_months"].notna() & (clinical["time_months"] <= 0)
    if invalid_time.any():
        raise ValueError("Prepared time_months must be positive")
    expression_ids = set(expression["sample_id"])
    missing_expression = sorted(set(clinical["sample_id"]) - expression_ids)
    if missing_expression:
        raise ValueError(f"Clinical samples absent from expression: {missing_expression[:10]}")
    genes = tuple(str(column) for column in expression.columns if column != "sample_id")
    if len(genes) != len(set(genes)):
        raise ValueError("Prepared expression contains duplicate gene columns")
    return PreparedTask(
        expression=expression,
        clinical=clinical,
        genes=genes,
        analysis_variant=str(analysis_variant).strip() if analysis_variant is not None else None,
        source=str(source).strip() if source is not None else None,
    )


def generate_lodo_units(task: PreparedTask, eligibility: dict[str, Any]) -> tuple[list[LodoUnit], pd.DataFrame]:
    analytic = task.clinical.dropna(subset=["event", "time_months"]).copy()
    analytic = analytic[analytic["event"].isin([0, 1]) & (analytic["time_months"] > 0)]
    units: list[LodoUnit] = []
    audit_rows: list[dict[str, Any]] = []
    for endpoint in sorted(analytic["endpoint"].unique()):
        endpoint_frame = analytic[analytic["endpoint"] == endpoint]
        for heldout in sorted(endpoint_frame["dataset_id"].unique()):
            test = endpoint_frame[endpoint_frame["dataset_id"] == heldout]
            train = endpoint_frame[endpoint_frame["dataset_id"] != heldout]
            train_pairs = permissible_pairs(train["time_months"], train["event"])
            test_pairs = permissible_pairs(test["time_months"], test["event"])
            reasons: list[str] = []
            checks = {
                "test_samples": (len(test), int(eligibility["min_test_samples"])),
                "train_samples": (len(train), int(eligibility["min_train_samples"])),
                "train_events": (int(train["event"].sum()), int(eligibility["min_train_events"])),
                "train_censored": (int((1 - train["event"]).sum()), int(eligibility["min_train_censored"])),
                "test_permissible_pairs": (test_pairs, int(eligibility["min_test_permissible_pairs"])),
                "train_permissible_pairs": (train_pairs, int(eligibility["min_train_permissible_pairs"])),
            }
            for name, (observed, minimum) in checks.items():
                if observed < minimum:
                    reasons.append(f"{name}={observed}<{minimum}")
            eligible = not reasons
            audit_rows.append(
                {
                    "endpoint": endpoint,
                    "heldout_dataset": heldout,
                    "eligible": eligible,
                    "reasons": ";".join(reasons),
                    "n_train": len(train),
                    "n_test": len(test),
                    "train_events": int(train["event"].sum()),
                    "test_events": int(test["event"].sum()),
                    "train_censored": int((1 - train["event"]).sum()),
                    "test_censored": int((1 - test["event"]).sum()),
                    "train_permissible_pairs": train_pairs,
                    "test_permissible_pairs": test_pairs,
                }
            )
            if eligible:
                units.append(
                    LodoUnit(
                        endpoint=str(endpoint),
                        heldout_dataset=str(heldout),
                        train_ids=tuple(train["sample_id"]),
                        test_ids=tuple(test["sample_id"]),
                        train_events=int(train["event"].sum()),
                        test_events=int(test["event"].sum()),
                        train_permissible_pairs=train_pairs,
                        test_permissible_pairs=test_pairs,
                    )
                )
    return units, pd.DataFrame(audit_rows)


def expression_matrix(task: PreparedTask, sample_ids: Iterable[str], genes: Iterable[str] | None = None) -> np.ndarray:
    genes = list(genes or task.genes)
    frame = task.expression.set_index("sample_id")
    missing_ids = [sample_id for sample_id in sample_ids if sample_id not in frame.index]
    if missing_ids:
        raise KeyError(f"Expression missing sample IDs: {missing_ids[:10]}")
    aligned = frame.reindex(index=list(sample_ids), columns=genes, fill_value=0.0)
    values = aligned.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    values[~np.isfinite(values)] = np.nan
    return values


@dataclass
class FoldRawPreprocessor:
    selected_indices: np.ndarray | None = None
    medians: np.ndarray | None = None
    scaler: StandardScaler | None = None
    fixed_schema: bool = False

    def fit(self, x: np.ndarray, *, min_nonmissing_fraction: float = 0.25, min_variance: float = 1e-8) -> "FoldRawPreprocessor":
        x = np.asarray(x, dtype=np.float32)
        fraction = np.mean(np.isfinite(x), axis=0)
        provisional = (
            np.arange(x.shape[1], dtype=int)
            if self.fixed_schema
            else np.where(fraction >= float(min_nonmissing_fraction))[0]
        )
        if provisional.size == 0:
            raise ValueError("No expression genes pass the training nonmissing filter")
        medians = np.nanmedian(x[:, provisional], axis=0)
        medians[~np.isfinite(medians)] = 0.0
        filled = np.where(np.isfinite(x[:, provisional]), x[:, provisional], medians)
        variance = np.var(filled, axis=0)
        keep = np.ones(len(provisional), dtype=bool) if self.fixed_schema else variance > float(min_variance)
        if not keep.any():
            raise ValueError("No expression genes pass the training variance filter")
        self.selected_indices = provisional[keep]
        self.medians = medians[keep].astype(np.float32)
        selected = np.where(np.isfinite(x[:, self.selected_indices]), x[:, self.selected_indices], self.medians)
        self.scaler = StandardScaler().fit(selected)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.selected_indices is None or self.medians is None or self.scaler is None:
            raise RuntimeError("FoldRawPreprocessor is not fitted")
        selected = np.asarray(x, dtype=np.float32)[:, self.selected_indices]
        selected = np.where(np.isfinite(selected), selected, self.medians)
        return self.scaler.transform(selected).astype(np.float32)

    def deployment_contract(self, genes: Iterable[str]) -> dict[str, Any]:
        """Return the complete frozen raw-expression transform as JSON data."""
        if self.selected_indices is None or self.medians is None or self.scaler is None:
            raise RuntimeError("FoldRawPreprocessor is not fitted")
        gene_order = [str(gene) for gene in genes]
        selected = self.selected_indices.astype(int)
        if selected.size and int(selected.max()) >= len(gene_order):
            raise ValueError("Raw preprocessor selected index exceeds the supplied gene order")
        return {
            "type": "training_only_filter_impute_standardize",
            "fixed_schema": self.fixed_schema,
            "source_gene_count": len(gene_order),
            "selected_indices": selected.tolist(),
            "selected_genes": [gene_order[index] for index in selected],
            "medians": self.medians.astype(float).tolist(),
            "scaler_mean": np.asarray(self.scaler.mean_, dtype=float).tolist(),
            "scaler_scale": np.asarray(self.scaler.scale_, dtype=float).tolist(),
            "scaler_var": np.asarray(self.scaler.var_, dtype=float).tolist(),
            "n_samples_seen": int(self.scaler.n_samples_seen_),
        }


def load_dataset_shards(
    prepared_dir: str | Path,
    dataset_ids: Iterable[str],
    *,
    gene_order: Iterable[str],
    allowed_sample_ids: Iterable[str] | None = None,
    expected_sha256_by_dataset: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Load only named dataset shards, failing closed on schema or identity drift.

    This is the strict deployment loader used by ``combat_train_only``.  It
    intentionally has no combined-expression fallback: opening a held-out
    shard before the frozen bundle exists would invalidate the experiment.
    """

    prepared_dir = Path(prepared_dir)
    order = [str(gene) for gene in gene_order]
    if not order or len(order) != len(set(order)):
        raise ValueError("Dataset-shard gene order must be nonempty and unique")
    expected_columns = ["sample_id", *order]
    requested = [str(value).strip() for value in dataset_ids]
    if not requested or any(not value for value in requested):
        raise ValueError("At least one nonempty dataset shard ID is required")
    if len(requested) != len(set(requested)):
        raise ValueError("Dataset shard IDs must be unique")
    frames: list[pd.DataFrame] = []
    for dataset_id in requested:
        path = prepared_dir / "dataset_shards" / f"{dataset_id}.csv.gz"
        if not path.is_file():
            raise FileNotFoundError(
                f"Strict train-only ComBat requires dataset shard {path}; "
                "combined expression fallback is forbidden"
            )
        if expected_sha256_by_dataset is not None:
            expected_sha256 = str(expected_sha256_by_dataset.get(dataset_id, "")).strip()
            if not expected_sha256:
                raise KeyError(f"Prepared manifest lacks a SHA256 for dataset shard {dataset_id}")
            observed_sha256 = _file_sha256(path)
            if observed_sha256 != expected_sha256:
                raise RuntimeError(
                    f"Dataset shard identity drift for {dataset_id}: "
                    f"expected={expected_sha256}, observed={observed_sha256}"
                )
        frame = pd.read_csv(path)
        if list(frame.columns) != expected_columns:
            raise ValueError(f"Dataset shard does not follow the locked gene order: {path}")
        frame["sample_id"] = frame["sample_id"].map(normalize_sample_id)
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"Dataset shard contains duplicate sample IDs: {path}")
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    if combined["sample_id"].duplicated().any():
        raise ValueError("Sample IDs overlap across requested dataset shards")
    if allowed_sample_ids is not None:
        allowed = [normalize_sample_id(value) for value in allowed_sample_ids]
        missing = sorted(set(allowed) - set(combined["sample_id"]))
        if missing:
            raise KeyError(f"Requested samples absent from dataset shards: {missing[:10]}")
        combined = combined.set_index("sample_id").reindex(allowed).reset_index()
    return combined


def _file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def read_dataset_shard_gene_order(
    prepared_dir: str | Path,
    dataset_id: str,
    *,
    expected_file_sha256: str,
    expected_gene_count: int,
    expected_order_sha256: str,
) -> tuple[str, ...]:
    """Read a raw prepared schema from one identity-locked training shard.

    The caller must choose a training dataset.  Reading only the CSV header
    prevents expression values from entering schema selection, while the file,
    count, and ordered-sequence hashes bind the result to preparation.
    """

    prepared_dir = Path(prepared_dir)
    normalized_dataset = str(dataset_id).strip()
    if not normalized_dataset:
        raise ValueError("Training shard dataset ID must be nonempty")
    path = prepared_dir / "dataset_shards" / f"{normalized_dataset}.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing training dataset shard: {path}")
    observed_file_sha256 = _file_sha256(path)
    if observed_file_sha256 != str(expected_file_sha256):
        raise RuntimeError(
            f"Training shard identity drift for {normalized_dataset}: "
            f"expected={expected_file_sha256}, observed={observed_file_sha256}"
        )
    columns = pd.read_csv(path, nrows=0).columns.astype(str).tolist()
    if not columns or columns[0] != "sample_id":
        raise ValueError(f"Training dataset shard must begin with sample_id: {path}")
    genes = tuple(columns[1:])
    if not genes or len(genes) != len(set(genes)):
        raise ValueError(f"Training dataset shard gene order must be nonempty and unique: {path}")
    if len(genes) != int(expected_gene_count):
        raise ValueError(
            f"Training dataset shard gene count differs from prepared manifest: "
            f"expected={expected_gene_count}, observed={len(genes)}, path={path}"
        )
    observed_order_sha256 = ordered_ids_sha256(genes)
    if observed_order_sha256 != str(expected_order_sha256):
        raise ValueError(
            f"Training dataset shard ordered-gene hash differs from prepared manifest: "
            f"expected={expected_order_sha256}, observed={observed_order_sha256}, path={path}"
        )
    return genes


def ordered_ids_sha256(values: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode("utf-8")).hexdigest()


def align_to_gene_order(
    task: PreparedTask,
    sample_ids: Iterable[str],
    gene_order: Iterable[str],
    *,
    fill_value: float | Iterable[float] = 0.0,
) -> tuple[np.ndarray, dict[str, int]]:
    order = [str(gene) for gene in gene_order]
    source = task.expression.set_index("sample_id")
    selected = source.reindex(index=list(sample_ids), columns=order)
    observed = int(sum(gene in task.genes for gene in order))
    values = selected.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    fill = np.asarray(fill_value, dtype=np.float32)
    if fill.ndim == 0:
        fill = np.full(len(order), float(fill), dtype=np.float32)
    if fill.shape != (len(order),):
        raise ValueError(f"Gene-alignment fill values must have shape {(len(order),)}; got {fill.shape}")
    values = np.where(np.isfinite(values), values, fill[None, :]).astype(np.float32)
    return values, {"model_genes": len(order), "observed_genes": observed, "missing_model_genes": len(order) - observed}


def training_horizon(time: Iterable[float], event: Iterable[int], *, at_risk_fraction: float = 0.2) -> float | None:
    time_array = np.asarray(list(time), dtype=float)
    event_array = np.asarray(list(event), dtype=int)
    event_times = np.unique(time_array[event_array == 1])
    if event_times.size == 0:
        return None
    candidates = []
    minimum_future = max(1, int(np.ceil(float(at_risk_fraction) * len(time_array))))
    for horizon in event_times:
        # Match timeROC/tdauc_helpers.R exactly: cumulative cases are failures
        # strictly before the evaluation horizon and dynamic controls remain
        # event-free beyond it.
        cases = int(np.sum((event_array == 1) & (time_array < horizon)))
        controls = int(np.sum(time_array > horizon))
        if cases >= 5 and controls >= max(5, minimum_future):
            candidates.append(float(horizon))
    return candidates[-1] if candidates else None
