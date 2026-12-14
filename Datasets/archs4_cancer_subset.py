#!/usr/bin/env python3
"""Replay the metadata rules used for the FoundationDX ARCHS4 cancer subset."""

import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import polars as pl


ROW = "hdf5_sample_row_idx"
DESCRIPTION_FIELDS = ("characteristics_ch1", "source_name_ch1", "title")
DISEASE_FIELD = "disease_diseasestate_combined"
EXCLUSION_FIELDS = (
    "characteristics_ch1", "source_name_ch1", "diagnosis", "tissue", "disease",
    "type", "sample type", DISEASE_FIELD, "batch", "tissue type",
)
CLASSIFICATION_FIELDS = (
    *DESCRIPTION_FIELDS, "disease", "type", "sample type", DISEASE_FIELD,
)
CANCER_TERMS = (
    "cancer", "tumor", "tumour", "carcinoma", "sarcoma", "leukemia", "lymphoma",
    "malignant", "metastasis", "metastatic", "neoplasm", "adenocarcinoma", "melanoma",
)
HEALTHY_TERMS = (
    "disease: normal", "disease: none", "disease: healthy", "disease: absent",
    "normal control", "healthy control", "non-diseased", "disease free",
    "no disease", "no known disease", "healthy donor", "normal tissue",
    "healthy volunteer", "control sample", "placebo", "cancer adjacent normal",
    "cancer-adjacent normal", "adjacent normal", "normal adjacent", "non-tumor",
    "non-tumour", "non-cancer", "noncancer", "cancer-free",
)
OTHER_DISEASE_TERMS = (
    "disease", "disorder", "syndrome", "pathology", "infection", "inflammation",
    "lesion", "fibrosis", "dystrophy", "failure", "cirrhosis", "necrosis",
    "degeneration", "pathogen", "virus", "bacteria",
)
XENOGRAFT_TERMS = (
    r"\bPDX\b", r"xenograft", r"xeno-?graft", r"patient.derived.xenograft",
    r"patient.derived.xeno-?graft", r"\bexplant", r"xenotransplant",
    r"xeno-?transplant", r"hetero-?transplant", r"heterotransplant",
)


def decode_text(value):
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return str(value)
    return value


def tissue_metadata(path: Path) -> pl.DataFrame:
    """Keep the original sample positions while applying the bulk and tissue filters."""
    with h5py.File(path, "r") as source:
        version = decode_text(source["meta/info/version"][()])
        if version != "2.5":
            raise ValueError(f"Expected ARCHS4 v2.5, found {version!r}")
        samples = source["meta/samples"]
        bulk = (samples["library_source"][:] == b"transcriptomic") & (
            samples["singlecellprobability"][:] < 0.5
        )
        metadata = pl.DataFrame({
            ROW: np.flatnonzero(bulk),
            **{name: [decode_text(value) for value in samples[name][:][bulk]]
               for name in DESCRIPTION_FIELDS},
        })
    tissue = pl.any_horizontal(
        pl.col("characteristics_ch1", "source_name_ch1").str.contains("(?i)tissue")
    )
    cell_annotation = pl.any_horizontal(
        pl.col(*DESCRIPTION_FIELDS).str.contains("(?i)cell ?line|cell ?type")
    )
    return metadata.filter(tissue & ~cell_annotation)


def add_characteristics(metadata: pl.DataFrame) -> pl.DataFrame:
    """Pivot the 50 most frequent descriptors and preserve the first value per sample."""
    pairs = metadata.select(
        ROW, pl.col("characteristics_ch1").str.split(",").alias("pair")
    ).explode("pair").with_columns(pl.col("pair").str.split(":"))
    descriptors = pairs.select(
        ROW,
        pl.col("pair").list.first().str.strip_chars().str.to_lowercase().alias("descriptor"),
        pl.col("pair").list.slice(1).list.join(":").str.strip_chars().alias("value"),
    )
    top = descriptors.group_by("descriptor").len().sort("len", descending=True).head(50)
    # Keep the original descriptor order for the first-value pivot.
    selected = descriptors.filter(pl.col("descriptor").is_in(top["descriptor"].implode()))
    wide = selected.pivot(
        on="descriptor", index=ROW, values="value", aggregate_function="first",
    )
    metadata = metadata.join(wide, on=ROW, how="left", maintain_order="left")
    fields = [name for name in ("disease state", "disease") if name in metadata.columns]
    if not fields:
        return metadata
    combined = (
        pl.concat_str(pl.col(*fields).fill_null(""), separator=" | ")
        .str.strip_chars()
        .str.replace(r"\|\s*\|", "|")
        .str.replace(r"^\s*\|\s*|\s*\|\s*$", "")
        .str.replace(r"\s+", " ")
    )
    return metadata.with_columns(
        pl.when(combined == "").then(None).otherwise(combined).alias(DISEASE_FIELD)
    )


def human_cell_line_names(path: Path) -> list[str]:
    """Read primary names for human Cellosaurus entries from the release 51 flat file."""
    names = set()
    name = None
    human = False
    release = None
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = line.strip()
            if record.startswith("Version:"):
                release = record.split(":", 1)[1].strip()
            elif record.startswith("ID "):
                name = record.split(maxsplit=1)[1]
            elif record.startswith("OX "):
                human |= "Homo sapiens" in record
            elif record == "//":
                if human and name:
                    names.add(name)
                name, human = None, False
    if release != "51.0":
        raise ValueError(f"Expected Cellosaurus 51.0, found {release!r}")
    return sorted(names)


def numeric_name(name: str) -> bool:
    try:
        float(name)
    except ValueError:
        return False
    return True


def exclude_cell_lines(metadata: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    """Match case-sensitive names within fields using the notebook's boundaries."""
    fields = [name for name in EXCLUSION_FIELDS if name in metadata.columns]
    values = pl.concat([metadata[name] for name in fields]).drop_nulls().unique()
    edge = "[^a-zA-Z0-9\\-'_]"
    patterns = [
        f"(?:^|{edge}){re.escape(name)}(?:{edge}|$)"
        for name in names if name not in {"N", "NA"} and not numeric_name(name)
    ]
    remaining = values
    for offset in range(0, len(patterns), 100):
        pattern = "|".join(patterns[offset:offset + 100])
        remaining = remaining.filter(~remaining.str.contains(pattern))
    excluded = values.filter(~values.is_in(remaining.implode())).implode()
    hits = pl.any_horizontal(pl.col(*fields).is_in(excluded).fill_null(False))
    return metadata.filter(~hits)


def exclude_pattern(metadata: pl.DataFrame, pattern: str) -> pl.DataFrame:
    fields = [name for name in EXCLUSION_FIELDS if name in metadata.columns]
    hits = pl.any_horizontal(pl.col(*fields).str.contains(pattern).fill_null(False))
    return metadata.filter(~hits)


def classify(metadata: pl.DataFrame) -> pl.DataFrame:
    fields = [name for name in CLASSIFICATION_FIELDS if name in metadata.columns]
    text = pl.concat_str(pl.col(*fields), separator=" ", ignore_nulls=True).str.to_lowercase()
    return metadata.with_columns(
        pl.when(text.str.contains_any(HEALTHY_TERMS)).then(pl.lit("Healthy"))
        .when(text.str.contains_any(CANCER_TERMS)).then(pl.lit("Cancer"))
        .when(text.str.contains_any(OTHER_DISEASE_TERMS)).then(pl.lit("Other Disease"))
        .otherwise(pl.lit("Healthy"))
        .alias("classification")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archs4", type=Path, required=True, help="ARCHS4 human_gene_v2.5.h5")
    parser.add_argument("--cellosaurus", type=Path, required=True, help="Release 51 cellosaurus.txt")
    parser.add_argument("--output", type=Path, required=True, help="New TSV of cancer sample indices")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    metadata = tissue_metadata(args.archs4)
    print(f"After bulk and tissue filters: {metadata.height:,}", flush=True)
    metadata = exclude_cell_lines(add_characteristics(metadata), human_cell_line_names(args.cellosaurus))
    print(f"After Cellosaurus exclusion: {metadata.height:,}", flush=True)
    metadata = exclude_pattern(metadata, "(?i)organoid")
    print(f"After organoid exclusion: {metadata.height:,}", flush=True)
    metadata = exclude_pattern(metadata, "(?i)(" + "|".join(XENOGRAFT_TERMS) + ")")
    print(f"After xenograft and explant exclusion: {metadata.height:,}", flush=True)
    classified = classify(metadata)
    for name, count in classified.group_by("classification").len().sort("classification").iter_rows():
        print(f"{name}: {count:,}")
    cancer = classified.filter(pl.col("classification") == "Cancer").select(ROW).sort(ROW)
    with args.output.open("xb") as output:
        cancer.write_csv(output, separator="\t")


if __name__ == "__main__":
    main()
