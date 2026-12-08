"""Protein-coding TPM preparation from the historical melanoma LODO adapter.

Source: foundationDX_d64/survival_extended/LODO/scripts/adapters/melanoma.py,
_normalise_ensembl, _load_ensembl_symbol_map, and _read_tcga_expression.
"""

import re

import numpy as np
import pandas as pd


def ensembl_id(value):
    return re.sub(r'\.[0-9]+$', '', re.sub(r'_PAR_Y$', '', str(value).strip()))


def protein_coding_map(path):
    table = pd.read_csv(path, nrows=2, dtype=str)
    table = table.set_index(table.columns[0], verify_integrity=True)
    symbols, types = table.loc['gene_symbol'], table.loc['gene_type']
    candidates = {}
    for column in table.columns:
        value = symbols[column]
        if types[column] != 'protein_coding' or pd.isna(value):
            continue
        aliases = {part.strip() for part in str(value).split('|')}
        aliases = {part for part in aliases if part and part.casefold() not in {'na', 'nan', 'none', 'null'}}
        if aliases:
            candidates.setdefault(ensembl_id(column), set()).update(aliases)
    mapping = {identifier: min(aliases) for identifier, aliases in candidates.items()}
    return mapping, {'annotation_path': str(path), 'n_mapped_ensembl_ids': len(mapping),
        'n_symbol_conflicts_resolved_lexicographically': sum(len(aliases) > 1 for aliases in candidates.values()),
        'normalization': 'strip_version_and_par_y'}


def read_linear_tpm(path, mapping):
    raw = pd.read_csv(path)
    ids = raw.iloc[:, 0].astype(str).str.slice(0, 12)
    if not ids.str.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}').all() or ids.duplicated().any():
        raise RuntimeError(f'Historical SKCM requires one profile per TCGA participant in {path}')
    genes = {column: mapping[ensembl_id(column)] for column in raw.columns[1:] if ensembl_id(column) in mapping}
    if not genes:
        raise RuntimeError(f'No protein-coding genes match the archived annotation in {path}')
    expression = raw[list(genes)].apply(pd.to_numeric, errors='coerce')
    expression.columns = list(genes.values())
    expression = expression.transpose().groupby(level=0, sort=True).median().transpose().astype(float)
    expression.index = ids
    if np.isinf(expression.to_numpy()).any() or (expression < 0).any().any():
        raise RuntimeError(f'Invalid historical SKCM TPM in {path}')
    return expression.sort_index()
