"""Frozen numerical helpers used by the historical trajectory scorer."""

import re

import json

import numpy as np

from pathlib import Path

from scipy.linalg import eigh

from scipy.stats import rankdata, norm

from sklearn.preprocessing import StandardScaler

def ssgsea_enrichment(raw, members, alpha=0.25, set_chunk=512):
    """ssGSEA enrichment scores (Barbie et al. 2009; GSVA method='ssgsea').

    raw:     [n_samples, n_genes] expression; only within-sample ranks matter.
    members: list of integer index arrays, one per gene set.
    Returns  [n_samples, n_sets] enrichment scores.

    The running sum walks genes from highest to lowest expression and the score
    is sum_i [P_in(i) - P_out(i)]. Summing the step functions gives this exact
    closed form, with R the ascending within-sample rank (ties averaged):
        ES = sum_{g in S} R_g^(alpha+1) / sum_{g in S} R_g^alpha
             - sum_{g not in S} R_g / (N - |S|)
    """
    raw = np.asarray(raw, dtype=np.float64)
    n_samples, n_genes = raw.shape
    rank = rankdata(raw, axis=1, method='average')
    rank_alpha = rank ** alpha
    rank_alpha1 = rank_alpha * rank
    rank_total = rank.sum(axis=1, keepdims=True)
    scores = np.empty((n_samples, len(members)), dtype=np.float64)
    for start in range(0, len(members), set_chunk):
        block = members[start:start + set_chunk]
        membership = np.zeros((n_genes, len(block)), dtype=np.float64)
        for j, ids in enumerate(block):
            membership[np.asarray(ids, dtype=np.int64), j] = 1.0
        size = membership.sum(axis=0)
        if (size < 1).any() or (size >= n_genes).any():
            raise ValueError('Every gene set needs at least one member and one non-member.')
        inside = (rank_alpha1 @ membership) / (rank_alpha @ membership)
        outside = (rank_total - rank @ membership) / (n_genes - size)
        scores[:, start:start + len(block)] = inside - outside
    return scores

def _ridge_parts(a, b, y):
    scaler = StandardScaler().fit(a)
    a = scaler.transform(a).astype(np.float64)
    b = scaler.transform(b).astype(np.float64)
    offset = y.mean(axis=0, keepdims=True)
    centered = y - offset
    if a.shape[1] > a.shape[0]:
        values, vectors = eigh(a @ a.T, check_finite=False)
        left = (b @ a.T) @ vectors
        right = vectors.T @ centered
    else:
        values, vectors = eigh(a.T @ a, check_finite=False)
        left = b @ vectors
        right = vectors.T @ (a.T @ centered)
    return left, np.maximum(values, 0), right, offset

def ridge_per_target(fit_x, tune_x, test_x, fit_y, tune_y, alphas):
    """Choose alpha per target on tune, refit on fit+tune, predict test (monitor).

    Monitor labels never enter fitting or alpha selection.
    """
    fit_x, tune_x, test_x = (np.asarray(v, np.float64) for v in (fit_x, tune_x, test_x))
    fit_y, tune_y = np.asarray(fit_y, np.float64), np.asarray(tune_y, np.float64)
    left, values, right, offset = _ridge_parts(fit_x, tune_x, fit_y)
    denominator = ((tune_y - tune_y.mean(axis=0)) ** 2).sum(axis=0)
    denominator = np.where(denominator > 1e-12, denominator, np.nan)
    tune_r2 = np.stack([
        1 - ((tune_y - (left @ (right / (values[:, None] + a)) + offset)) ** 2).sum(axis=0) / denominator
        for a in alphas])
    chosen = np.argmax(np.nan_to_num(tune_r2, nan=-np.inf), axis=0)
    left, values, right, offset = _ridge_parts(
        np.concatenate([fit_x, tune_x]), test_x, np.concatenate([fit_y, tune_y]))
    prediction = np.empty((len(test_x), fit_y.shape[1]))
    for k, alpha in enumerate(alphas):
        columns = chosen == k
        if columns.any():
            prediction[:, columns] = left @ (right[:, columns] / (values[:, None] + alpha)) + offset[:, columns]
    return prediction, np.asarray(alphas)[chosen]

def r2_by_column(y, prediction):
    y, prediction = np.asarray(y, np.float64), np.asarray(prediction, np.float64)
    denominator = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    result = np.full(y.shape[1], np.nan)
    valid = denominator > 1e-12
    result[valid] = 1 - ((y[:, valid] - prediction[:, valid]) ** 2).sum(axis=0) / denominator[valid]
    return result

def check_column_order(collection, matrix, names, canonical):
    """Fail fast if the gene list does not match the matrix column order.

    With the right list, translation/elongation pathways are mostly RPL*/RPS*
    genes and olfactory signalling mostly OR* genes; a wrong order gives ~0%.
    """
    import re
    canonical = np.array([str(g).upper() for g in canonical])
    checks = ((r'(?i)peptide chain elongation|eukaryotic translation elongation', r'RP[LS]\d', 'RPL/RPS'),
              (r'(?i)olfactory', r'OR\d', 'OR'))
    for name_pattern, gene_pattern, label in checks:
        rows = [i for i, n in enumerate(names) if re.search(name_pattern, str(n))]
        if not rows:
            continue
        share = max(np.mean([bool(re.match(gene_pattern, g)) for g in canonical[np.flatnonzero(matrix[i])]])
                    for i in rows)
        print(f'[SSGSEA] {collection} gene-order check: {label} genes in matching pathways = {share:.0%}', flush=True)
        if share < 0.3:
            raise ValueError(f'{collection}: PINNED_GENE_NAMES does not match the matrix column order '
                             f'(only {share:.0%} {label} genes where most are expected).')

def load_pinned_programs(npz_path, json_path, gene_names_path, genes, collections, min_genes, max_genes):
    """Pinned membership matrices -> {name: model gene indices} per collection.

    Accepts both layouts used in the project:
      programs.npz + programs.json: one [n_pathways, n_genes] array per collection
          (e.g. key 'reactome'), names in json['collections'][key]['names'];
      prepared/pathways.npz: 'membership', 'collections', 'names' arrays.
    Matrix columns follow the canonical gene list (gene_names.txt); genes are
    mapped onto the model's genes by case-insensitive exact symbol, like
    prepare_pathways(). Nothing is merged across collections.
    """
    data = np.load(npz_path, allow_pickle=False)
    meta = json.loads(Path(json_path).read_text()) if json_path and Path(json_path).is_file() else {}
    if gene_names_path is not None:
        if str(gene_names_path).endswith('.json'):     # e.g. fdx_probes/prepared/gene_mapping.json
            mapping = json.loads(Path(gene_names_path).read_text())
            key = next((k for k in ('archs4', 'genes', 'gene_names') if k in mapping), None)
            if key is None:
                raise ValueError(f'{gene_names_path} has no archs4/genes/gene_names list.')
            canonical = mapping[key]
        else:
            canonical = Path(gene_names_path).read_text().splitlines()
    else:
        canonical = next((meta[k] for k in ('genes', 'gene_names', 'canonical_genes') if k in meta), None)
        if canonical is None:
            raise ValueError('Set PINNED_GENE_NAMES to the gene list that orders the matrix columns '
                             '(programs.json does not store it).')
    lookup = {g.upper(): i for i, g in enumerate(genes)}
    if len(lookup) != len(genes):
        raise ValueError('Ambiguous case-insensitive model gene symbols.')
    column_to_model = np.array([lookup.get(str(g).upper(), -1) for g in canonical])

    blocks = []
    if 'membership' in data.files:
        labels = data['collections'].astype(str)
        for c in collections:
            rows = np.flatnonzero(np.char.lower(labels) == c.lower())
            blocks.append((c, data['membership'][rows], data['names'][rows].astype(str)))
    else:
        for c in collections:
            if c not in data.files:
                raise ValueError(f'Collection {c!r} not in {npz_path} (has {data.files}).')
            names = meta['collections'][c]['names']
            blocks.append((c, data[c], np.asarray(names, dtype=str)))

    kept, every, coverage, collection_of = {}, {}, [], {}
    for collection, matrix, names in blocks:
        if matrix.shape[1] != len(canonical) or len(names) != matrix.shape[0]:
            raise ValueError(f'{collection}: matrix {matrix.shape} does not match '
                             f'{len(names)} names / {len(canonical)} canonical genes.')
        check_column_order(collection, matrix, names, canonical)
        for name, row in zip(names, matrix):
            members = column_to_model[np.flatnonzero(row)]
            ids = np.unique(members[members >= 0]).astype(np.int64)
            every[name] = ids
            keep = min_genes <= len(ids) <= max_genes
            coverage.append({'collection': collection, 'name': name, 'source_genes': int(row.sum()),
                             'mapped_genes': len(ids), 'kept': keep})
            if keep:
                if name in kept:
                    raise ValueError(f'Duplicate pathway name across collections: {name}')
                kept[name], collection_of[name] = ids, collection
    if not kept:
        raise ValueError('No pinned pathway passed the size filter after mapping.')
    lost = [c for c in coverage if not c['kept']]
    print(f'[SSGSEA] Pinned programs: {len(kept)} kept, {len(lost)} outside '
          f'{min_genes}-{max_genes} mapped genes after mapping to the model genes.', flush=True)
    return kept, every, coverage, collection_of

def fixed_context(n_genes, must_include, must_exclude, context_size, rng):
    must_include = np.unique(np.asarray(must_include, dtype=np.int64))
    allowed = np.setdiff1d(np.setdiff1d(np.arange(n_genes), must_exclude), must_include)
    if len(must_include) > context_size:
        raise ValueError(f'{len(must_include)} required genes exceed the context size {context_size}.')
    if len(allowed) < context_size - len(must_include):
        raise ValueError(f'Only {len(allowed)} allowed genes to fill a context of {context_size}.')
    fill = rng.choice(allowed, context_size - len(must_include), replace=False)
    return np.sort(np.concatenate([must_include, fill]))
