"""Source scale and lexicographic GPL570 mapping kernels from the colon adapter."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from .sts_expression import _open_text


def _scale_summary(values: np.ndarray) -> dict[str, float | int]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        raise ValueError("Expression matrix has no finite values")
    return {
        "n_finite": int(finite.size),
        "minimum": float(finite.min()),
        "median": float(np.median(finite)),
        "p99": float(np.quantile(finite, 0.99)),
        "maximum": float(finite.max()),
    }


def _transform_geo(
    dataset_id: str,
    expression: pd.DataFrame,
    cohort: dict[str, Any],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = _scale_summary(expression.to_numpy(copy=False))
    transform = cohort["expression_transform"]
    if dataset_id == "GSE33113":
        if transform != "log2p1_exactly_once":
            raise ValueError("GSE33113 must declare log2p1_exactly_once")
        preprocessing = config["preprocessing"]
        threshold = float(preprocessing["gse33113_linear_p99_minimum"])
        if raw["minimum"] < 0 or raw["p99"] <= threshold:
            raise RuntimeError(
                "GSE33113 raw expression does not look linear; refusing a possible "
                f"double log2(x+1). Observed scale={raw}"
            )
        log2_qc = np.log2(expression.astype(np.float64) + 1.0).astype(np.float32)
        qc_scale = _scale_summary(log2_qc.to_numpy(copy=False))
        median_low, median_high = map(
            float, preprocessing["gse33113_processed_median_range"]
        )
        if not (
            median_low <= qc_scale["median"] <= median_high
            and qc_scale["p99"] < float(preprocessing["gse33113_processed_p99_maximum"])
            and qc_scale["maximum"] < float(preprocessing["gse33113_processed_maximum"])
        ):
            raise RuntimeError(
                "GSE33113 post-transform distribution is not log-like; "
                f"observed log2 QC scale={qc_scale}"
            )
        output = np.log2(expression.astype(np.float64) + 1.0).astype(np.float32)
        processed = _scale_summary(output.to_numpy(copy=False))
    else:
        if transform != "prelogged_log2_identity":
            raise ValueError(f"{dataset_id}: unexpected transform {transform!r}")
        if raw["p99"] >= 25.0:
            raise RuntimeError(
                f"{dataset_id}: prelogged input is not log-like; observed scale={raw}"
            )
        output = expression.astype(np.float32)
        processed = _scale_summary(output.to_numpy(copy=False))
    return output, {
        "transform": transform,
        "transform_application_count": 1,
        "model_input_coordinate": "log2_expression",
        "raw_scale": raw,
        "processed_scale": processed,
    }


def _read_gpl_annotation(path: Path) -> pd.DataFrame:
    rows: list[tuple[str, str]] = []
    header: list[str] | None = None
    id_index = -1
    symbol_index = -1
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith("ID\t"):
                header = line.rstrip("\r\n").split("\t")
                id_index = header.index("ID")
                symbol_index = header.index("Gene symbol")
                continue
            if header is None or line.startswith(("!", "#")) or not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) > max(id_index, symbol_index):
                rows.append((parts[id_index].strip(), parts[symbol_index].strip()))
    if header is None:
        raise ValueError(f"Could not find 'ID'/'Gene symbol' header in {path}")
    return pd.DataFrame(rows, columns=["probe", "raw_gene_symbol"])


def _build_probe_map(
    annotation_path: Path, common_probes: set[str], genes: list[str]
) -> tuple[dict[str, str], int]:
    annotation = _read_gpl_annotation(annotation_path)
    annotation["gene"] = (
        annotation["raw_gene_symbol"].astype(str).str.split("///").str[0].str.strip()
    )
    usable = annotation[
        annotation["probe"].isin(common_probes)
        & ~annotation["probe"].str.startswith("AFFX")
        & annotation["gene"].ne("")
        & annotation["gene"].ne("---")
        & annotation["gene"].str.lower().ne("nan")
    ].copy()
    usable = usable.sort_values(["gene", "probe"]).drop_duplicates("gene", keep="first")
    target = set(genes)
    usable = usable[usable["gene"].isin(target)]
    return dict(zip(usable["gene"], usable["probe"])), int(len(usable))

