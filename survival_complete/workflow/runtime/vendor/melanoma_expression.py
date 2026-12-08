"""Source-coordinate and median-collapse kernels from the sealed melanoma expansion."""
from __future__ import annotations
import csv,math,re
from pathlib import Path
from .sts_expression import _open_text as open_text


def transform_values(values, coordinate):
    import numpy as np
    a = np.asarray(values, dtype=np.float64)
    if np.isinf(a).any():
        raise ValueError("Infinite source expression")
    if coordinate in {"TPM", "published_normalized_counts", "linear_cubic_spline_intensity"}:
        if (a[np.isfinite(a)] < 0).any():
            raise ValueError(f"Negative measurements in declared nonnegative coordinate: {coordinate}")
        return np.log1p(a)
    if coordinate in {"published_log2_CPM", "published_VST_quantile_intensity"}:
        return a * math.log(2.0)
    raise ValueError(f"Unsupported source coordinate: {coordinate}")


def symbols(source_id, mapping, panel):
    value = str(source_id).strip()
    if value.lower() in {"nan", "na", "", "---"}:
        return []
    if value.startswith("ENSG"):
        stable = re.sub(r"\.\d+(?=_PAR_Y$|$)", "", value).removesuffix("_PAR_Y")
        mapped = mapping.get(stable)
        return [mapped] if mapped in panel else []
    result = set()
    for name in re.split(r"\s*(?:///|;|\|)\s*", value):
        if name in panel:
            result.add(name)
    return sorted(result)


def align_frame(frame, coordinate, genes, mapping, annotation=None):
    """Collapse repeated mapped genes by median in transformed source coordinates."""
    import numpy as np
    import pandas as pd
    panel = set(genes)
    indices, names, audit = [], [], []
    for i, source in enumerate(frame.index):
        targets = symbols(annotation.get(str(source), "") if annotation is not None else source, mapping, panel)
        audit.append({"source_gene_or_probe": str(source), "mapped_model_genes": "|".join(targets)})
        for target in targets:
            indices.append(i)
            names.append(target)
    if not names:
        raise ValueError("Source annotation maps no model genes")
    # Check the declared scale on the complete source, including genes not in the model.
    values = transform_values(frame.to_numpy(dtype=np.float64), coordinate)
    mapped = pd.DataFrame(values[indices], index=names, columns=frame.columns)
    aligned = mapped.groupby(level=0, sort=False).median().reindex(genes)
    return aligned, audit, {
        "n_source_rows": len(frame), "n_mapped_source_rows": len(set(indices)),
        "n_model_genes_mapped": len(set(names)),
        "n_duplicate_or_multitarget_assignments": len(names) - len(set(names)),
        "aggregation": "median_after_source_transform",
    }


def annotation_map(path):
    with open_text(path) as f:
        for line in f:
            if line.startswith("ID\t"):
                columns = next(csv.reader([line.rstrip("\r\n")], delimiter="\t"))
                break
        else:
            raise ValueError(f"No GEO annotation table header: {path}")
        if "Gene symbol" not in columns:
            raise ValueError(f"No Gene symbol column: {path}")
        position = columns.index("Gene symbol")
        result = {}
        for row in csv.reader(f, delimiter="\t"):
            if not row or row[0].startswith(("!", "^", "#")):
                continue
            if len(row) != len(columns):
                raise ValueError(f"Malformed platform annotation: {path}: {row[0]}")
            key, value = row[0], row[position]
            if key in result and result[key] != value:
                raise ValueError(f"Conflicting annotation for probe: {key}")
            result[key] = value
    return result


def geo_expression(path, columns):
    import pandas as pd
    with open_text(path) as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
        else:
            raise ValueError(f"GEO expression table is absent: {path}")
        frame = pd.read_csv(f, sep="\t", comment="!", usecols=["ID_REF", *columns],
                            index_col="ID_REF", low_memory=False)
    return frame.loc[:, columns]

