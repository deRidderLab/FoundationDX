"""Checkpoint-independent source expression readers preserved from the STS adapter."""
from __future__ import annotations
import csv,gzip,math
from pathlib import Path
from functools import lru_cache
from typing import Any


def _present(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _normalise_samples(values: Any, policy: str) -> Any:
    series = values.astype(str).str.strip()
    if policy == "strip":
        return series
    if policy == "tcga_patient_barcode":
        return series.str.upper().str.slice(0, 12)
    raise ValueError(f"Unsupported sample normalization policy: {policy!r}")


def _apply_filters(frame: Any, filters: list[dict[str, Any]], label: str) -> Any:
    selected = frame
    for item in filters:
        column = item.get("column")
        if column not in selected.columns:
            raise ValueError(f"{label}.filters: missing column {column!r}")
        if "equals" not in item:
            raise ValueError(f"{label}.filters: only 'equals' is supported")
        selected = selected.loc[selected[column].astype(str) == str(item["equals"])]
    return selected


def _open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="strict", newline="") if path.suffix == ".gz" else path.open("rt", encoding="utf-8", errors="strict", newline="")


def _read_geo_series_matrix(path: Path) -> tuple[Any, dict[str, Any]]:
    import pandas as pd

    rows: list[list[str]] = []
    header: list[str] | None = None
    metadata_samples: list[str] | None = None
    in_table = False
    ended = False
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith("!Sample_geo_accession"):
                metadata_samples = next(csv.reader([line], delimiter="\t"))[1:]
            elif line.startswith("!series_matrix_table_begin"):
                if in_table:
                    raise ValueError(f"Duplicate GEO table begin marker in {path}")
                in_table = True
            elif line.startswith("!series_matrix_table_end"):
                ended = True
                break
            elif in_table:
                fields = next(csv.reader([line], delimiter="\t"))
                if header is None:
                    header = fields
                    if not header or header[0] != "ID_REF":
                        raise ValueError(f"Unexpected GEO expression header in {path}")
                else:
                    if len(fields) != len(header):
                        raise ValueError(
                            f"GEO expression row width {len(fields)} != {len(header)} in {path}"
                        )
                    rows.append(fields)
    if header is None or not ended:
        raise ValueError(f"Incomplete GEO series-matrix expression table in {path}")
    if metadata_samples is not None and header[1:] != metadata_samples:
        raise ValueError(f"GEO metadata/expression sample order differs in {path}")
    frame = pd.DataFrame(rows, columns=header)
    return frame, {
        "reader": "geo_series_matrix",
        "source_feature_rows": len(rows),
        "source_sample_columns": len(header) - 1,
    }


@lru_cache(maxsize=16)
def _read_ensembl_mapping_cached(
    path_string: str,
    feature_column: str,
    symbol_column: str,
    type_column: str,
    allowed_types: tuple[str, ...],
) -> tuple[dict[str, str], dict[str, Any]]:
    import pandas as pd

    path = Path(path_string)
    usecols = [feature_column, symbol_column]
    if type_column:
        usecols.append(type_column)
    frame = pd.read_csv(path, usecols=usecols, encoding="utf-8-sig")
    source_rows = len(frame)
    if type_column and allowed_types:
        frame = frame.loc[frame[type_column].astype(str).isin(allowed_types)]
    frame = frame.dropna(subset=[feature_column, symbol_column]).copy()
    frame[feature_column] = frame[feature_column].astype(str).str.split(".").str[0]
    frame[symbol_column] = frame[symbol_column].astype(str).str.strip()
    frame = frame.loc[frame[symbol_column].ne("") & frame[symbol_column].ne("---")]
    frame = frame.drop_duplicates(subset=feature_column, keep="first")
    mapping = dict(zip(frame[feature_column], frame[symbol_column]))
    return mapping, {
        "annotation_source_rows": source_rows,
        "annotation_filtered_unique_features": len(mapping),
    }


def _read_ensembl_annotation(spec: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    return _read_ensembl_mapping_cached(
        str(Path(spec["path"]).resolve()),
        str(spec["feature_column"]),
        str(spec["symbol_column"]),
        str(spec.get("type_column") or ""),
        tuple(str(value) for value in spec.get("allowed_types", [])),
    )


def _read_geo_annotation(spec: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    path = Path(spec["path"])
    feature_column = str(spec["feature_column"])
    symbol_column = str(spec["symbol_column"])
    control_column = spec.get("control_column")
    excluded_controls = {str(value).casefold() for value in spec.get("exclude_control_values", [])}
    excluded_prefixes = tuple(str(value) for value in spec.get("exclude_feature_prefixes", []))
    separator = spec.get("multi_symbol_separator")
    header: list[str] | None = None
    mapping: dict[str, str] = {}
    source_rows = excluded_rows = multi_symbol_rows = 0
    with _open_text(path) as handle:
        for line in handle:
            if header is None:
                candidate = line.rstrip("\r\n").split("\t")
                required = {feature_column, symbol_column}
                if control_column:
                    required.add(str(control_column))
                if required <= set(candidate):
                    header = candidate
                continue
            if not line.strip() or line.startswith("!") or line.startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < len(header):
                fields.extend([""] * (len(header) - len(fields)))
            row = dict(zip(header, fields))
            source_rows += 1
            feature = row.get(feature_column, "").strip()
            symbol = row.get(symbol_column, "").strip()
            control = row.get(str(control_column), "").strip().casefold() if control_column else ""
            if excluded_prefixes and feature.startswith(excluded_prefixes):
                excluded_rows += 1
                continue
            if control in excluded_controls:
                excluded_rows += 1
                continue
            if separator and separator in symbol:
                multi_symbol_rows += 1
                symbol = symbol.split(separator)[0].strip()
            if feature and symbol and symbol not in {"---", "NA", "nan"}:
                mapping.setdefault(feature, symbol)
    if header is None:
        raise ValueError(f"Annotation header not found in {path}")
    return mapping, {
        "annotation_source_rows": source_rows,
        "annotation_filtered_unique_features": len(mapping),
        "annotation_excluded_control_rows": excluded_rows,
        "annotation_multi_symbol_rows": multi_symbol_rows,
    }


def _apply_transform(frame: Any, name: str) -> Any:
    import numpy as np

    if name == "identity":
        return frame
    if name == "log2_identity":
        return frame
    if name == "log2p1":
        if (frame < 0).any().any():
            raise ValueError("log2p1 transform received negative expression values")
        return np.log2(frame + 1.0)
    if name == "log2p1_cpm":
        raise ValueError("log2p1_cpm must be applied by the count-matrix loader")
    raise ValueError(f"Unsupported expression transform: {name!r}")


def _load_delimited_expression(path: Path, spec: dict[str, Any], cohort_id: str) -> tuple[Any, dict[str, Any]]:
    import pandas as pd

    sep = spec["separator"]
    orientation = spec["orientation"]
    filters = spec.get("filters", [])
    if orientation == "features_by_samples":
        raw = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
        raw = _apply_filters(raw, filters, f"cohorts[{cohort_id}].expression")
        feature_column = spec.get("feature_column") or raw.columns[0]
        if feature_column not in raw.columns:
            raise ValueError(f"Missing expression feature column {feature_column!r} for {cohort_id}")
        features = raw.pop(feature_column).astype(str).str.strip()
        geo_end_marker = features.eq("!series_matrix_table_end")
        n_geo_end_markers = int(geo_end_marker.sum())
        if n_geo_end_markers > 1:
            raise ValueError(
                f"Multiple GEO table-end markers in delimited expression for {cohort_id}"
            )
        if n_geo_end_markers:
            raw = raw.loc[~geo_end_marker].copy()
            features = features.loc[~geo_end_marker].copy()
        raw.index = features
        expression = raw.T
        audit = {
            "reader": "delimited_matrix_features_by_samples",
            "source_feature_rows": len(raw) + n_geo_end_markers,
            "retained_expression_feature_rows": len(raw),
            "source_sample_columns": raw.shape[1],
            "geo_table_end_marker_rows_removed": n_geo_end_markers,
        }
    else:
        chunks = []
        for chunk in pd.read_csv(path, sep=sep, encoding="utf-8-sig", chunksize=256):
            selected = _apply_filters(chunk, filters, f"cohorts[{cohort_id}].expression")
            if not selected.empty:
                chunks.append(selected)
        if not chunks:
            raise ValueError(f"No expression samples remain for {cohort_id}")
        raw = pd.concat(chunks, ignore_index=True)
        sample_column = spec["sample_column"]
        if sample_column not in raw.columns:
            raise ValueError(f"Missing expression sample column {sample_column!r} for {cohort_id}")
        expression_samples = raw.pop(sample_column)
        metadata = set(spec.get("metadata_columns", []))
        raw = raw.drop(columns=[column for column in metadata if column in raw], errors="ignore")
        expression = raw
        expression.index = expression_samples.astype(str).str.strip().values
        audit = {
            "reader": "delimited_matrix_samples_by_features",
            "source_feature_rows": expression.shape[1],
            "source_sample_columns": expression.shape[0],
        }
    return expression, audit


def _select_expression_samples(
    expression: Any,
    selection: dict[str, Any],
    cohort_id: str,
) -> tuple[Any, dict[str, Any]]:
    """Apply a locked, outcome-independent analysis-expression sample universe."""

    import pandas as pd

    if selection.get("kind") != "include_ids_from_table":
        raise ValueError(f"Unsupported expression sample selection for {cohort_id}")
    table = pd.read_csv(
        selection["path"],
        sep=selection["separator"],
        encoding="utf-8-sig",
        usecols=[selection["column"]],
    )
    raw_ids = table[selection["column"]]
    if raw_ids.isna().any():
        raise ValueError(f"Blank selected expression sample ID for {cohort_id}")
    selected_ids = _normalise_samples(raw_ids, "strip").astype(str)
    if selected_ids.eq("").any():
        raise ValueError(f"Blank selected expression sample ID for {cohort_id}")
    if selected_ids.duplicated().any():
        duplicates = sorted(selected_ids[selected_ids.duplicated()].unique())[:5]
        raise ValueError(f"Duplicate selected expression sample IDs for {cohort_id}: {duplicates}")
    expected_count = int(selection["expected_count"])
    if len(selected_ids) != expected_count:
        raise ValueError(
            f"Selected expression sample count for {cohort_id} is {len(selected_ids)}, "
            f"expected {expected_count}"
        )
    missing = sorted(set(selected_ids) - set(expression.index.astype(str)))
    if missing:
        raise ValueError(
            f"Selected expression samples absent from source matrix for {cohort_id}: {missing[:5]}"
        )
    selected = expression.loc[selected_ids.tolist()].copy()
    return selected, {
        "sample_selection_kind": selection["kind"],
        "sample_selection_basis": selection["basis"],
        "n_samples_before_selection": int(expression.shape[0]),
        "n_samples_after_selection": int(selected.shape[0]),
    }


def _collapse_expression_features(
    expression: Any,
    mapping: dict[str, str],
    *,
    aggregation: str,
) -> tuple[Any, dict[str, Any]]:
    source_features = [str(value).split(".")[0] for value in expression.columns]
    mapped_pairs = [
        (original, mapping.get(normalized))
        for original, normalized in zip(expression.columns.astype(str), source_features)
    ]
    mapped_pairs = [(feature, symbol) for feature, symbol in mapped_pairs if _present(symbol)]
    if not mapped_pairs:
        raise ValueError("No expression features map to gene symbols")
    if aggregation == "lexicographic_probe_id":
        selected: dict[str, str] = {}
        for feature, symbol in sorted(mapped_pairs, key=lambda item: (str(item[1]), str(item[0]))):
            selected.setdefault(str(symbol), str(feature))
        output = expression.loc[:, [selected[symbol] for symbol in sorted(selected)]].copy()
        output.columns = sorted(selected)
    elif aggregation == "sum":
        selected_features = [feature for feature, _ in mapped_pairs]
        symbols = [str(symbol) for _, symbol in mapped_pairs]
        output = expression.loc[:, selected_features].copy()
        output.columns = symbols
        output = output.T.groupby(level=0, sort=True).sum().T
    else:
        raise ValueError(f"Unsupported feature aggregation policy: {aggregation!r}")
    return output, {
        "source_features_mapped": len(mapped_pairs),
        "mapped_gene_symbols": output.shape[1],
        "mapping_collisions_resolved": len(mapped_pairs) - output.shape[1],
    }


def _load_expression(cohort: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    import numpy as np
    import pandas as pd

    cohort_id = str(cohort["id"])
    spec = cohort["expression"]
    path = Path(spec["path"])
    if spec["format"] == "geo_series_matrix":
        raw, audit = _read_geo_series_matrix(path)
        feature_column = spec.get("feature_column") or raw.columns[0]
        features = raw.pop(feature_column).astype(str).str.strip()
        raw.index = features
        expression = raw.T
    else:
        expression, audit = _load_delimited_expression(path, spec, cohort_id)

    expression.index = _normalise_samples(
        expression.index.to_series(), cohort["sample"]["normalization"]
    ).values
    expected_source_count = int(spec.get("expected_source_sample_count", spec["expected_sample_count"]))
    if expression.shape[0] != expected_source_count:
        raise ValueError(
            f"Source expression sample count for {cohort_id} is {expression.shape[0]}, "
            f"expected {expected_source_count}"
        )
    sample_selection = spec.get("sample_selection")
    if isinstance(sample_selection, dict):
        expression, selection_audit = _select_expression_samples(
            expression,
            sample_selection,
            cohort_id,
        )
        audit.update(selection_audit)
    expected_analysis_count = int(spec["expected_sample_count"])
    if expression.shape[0] != expected_analysis_count:
        raise ValueError(
            f"Analysis expression sample count for {cohort_id} is {expression.shape[0]}, "
            f"expected {expected_analysis_count}"
        )
    expression = expression.apply(pd.to_numeric, errors="coerce")
    expression.columns = expression.columns.astype(str).str.strip()
    if expression.index.duplicated().any():
        duplicates = sorted(expression.index[expression.index.duplicated()].unique())[:5]
        raise ValueError(f"Duplicate normalized expression sample IDs for {cohort_id}: {duplicates}")
    if expression.columns.duplicated().any():
        duplicates = sorted(expression.columns[expression.columns.duplicated()].unique())[:5]
        raise ValueError(f"Duplicate source expression features for {cohort_id}: {duplicates}")
    source_values = expression.to_numpy(dtype=float)
    if not np.isfinite(source_values).all():
        raise ValueError(f"Source expression matrix for {cohort_id} contains nonfinite values")

    annotation = cohort["annotation"]
    kind = annotation["kind"]
    mapping_audit: dict[str, Any] = {}
    transform_name = cohort["transform"]["name"]
    if kind == "geo_platform_annotation":
        mapping, annotation_audit = _read_geo_annotation(annotation)
        expression, mapping_audit = _collapse_expression_features(
            expression,
            mapping,
            aggregation="lexicographic_probe_id",
        )
        mapping_audit.update(annotation_audit)
    elif kind == "ensembl_to_symbol":
        mapping, annotation_audit = _read_ensembl_annotation(annotation)
        if transform_name == "log2p1_cpm":
            numeric = expression.to_numpy(dtype=float)
            if not np.isfinite(numeric).all() or (numeric < 0).any():
                raise ValueError(f"Raw count matrix for {cohort_id} must be finite and nonnegative")
            if not np.equal(numeric, np.floor(numeric)).all():
                raise ValueError(f"Raw count matrix for {cohort_id} must contain integers")
            library_sizes = expression.sum(axis=1)
            if (library_sizes <= 0).any():
                raise ValueError(f"Raw count matrix for {cohort_id} has a zero library")
            expression, mapping_audit = _collapse_expression_features(
                expression,
                mapping,
                aggregation=str(annotation.get("aggregation", "sum")),
            )
            expression = np.log2(expression.div(library_sizes, axis=0) * 1_000_000.0 + 1.0)
            mapping_audit.update(
                {
                    "library_size_min": float(library_sizes.min()),
                    "library_size_max": float(library_sizes.max()),
                    "library_normalization": "counts_per_million_full_source_library",
                }
            )
        else:
            expression, mapping_audit = _collapse_expression_features(
                expression,
                mapping,
                aggregation=str(annotation.get("aggregation", "sum")),
            )
        mapping_audit.update(annotation_audit)
    elif kind not in {
        "gene_symbols_in_expression_columns",
        "gene_symbols_in_feature_column",
    }:
        raise ValueError(f"Unsupported annotation kind for {cohort_id}: {kind!r}")

    if transform_name != "log2p1_cpm":
        expression = _apply_transform(expression, transform_name)
    expression = expression.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    if expression.columns.duplicated().any():
        raise ValueError(f"Duplicate mapped gene symbols remain for {cohort_id}")
    values = expression.to_numpy(dtype=float)
    audit.update(mapping_audit)
    audit.update(
        {
            "n_expression_samples": expression.shape[0],
            "n_genes_after_mapping": expression.shape[1],
            "nonfinite_values_after_transform": int((~np.isfinite(values)).sum()),
            "transform": transform_name,
            "transformed_min": float(np.nanmin(values)),
            "transformed_max": float(np.nanmax(values)),
        }
    )
    expression.index = expression.index.astype(str)
    expression.index.name = "sample_id"
    return expression.astype("float32"), audit

