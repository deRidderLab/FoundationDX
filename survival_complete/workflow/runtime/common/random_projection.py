"""Fixed gene projection, training-only scaling, and audited expression inputs."""

import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from . import core
from .random_projection_design import DIMENSIONS, SEED


def draw_projection(n_genes):
    generator = np.random.Generator(np.random.PCG64(SEED))
    values = generator.standard_normal((n_genes, DIMENSIONS))
    row_rms = np.sqrt(np.mean(np.square(values), axis=1, keepdims=True))
    return (values / row_rms).astype(np.float32)


def fit_scaler(training):
    training = np.asarray(training, dtype=np.float64)
    if training.ndim != 2 or len(training) == 0 or np.isinf(training).any():
        raise ValueError('Expected a training expression matrix with finite or missing values')
    observed = ~np.isnan(training)
    counts = observed.sum(axis=0)
    mean = np.divide(np.nansum(training, axis=0), counts, where=counts > 0,
                     out=np.zeros(training.shape[1], np.float64))
    centered = np.subtract(training, mean, where=observed, out=np.zeros_like(training))
    variance = np.divide(np.einsum('ij,ij->j', centered, centered), counts, where=counts > 0,
                         out=np.zeros_like(mean))
    if not np.isfinite(variance).all():
        raise ValueError('Nonfinite training expression variance')
    active = (counts > 1) & (variance > 0)
    scale = np.sqrt(variance, where=active, out=np.ones_like(variance))
    return {'mean': mean, 'scale': scale, 'observed': counts, 'active': active}


def standardize(values, scaler):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != len(scaler['mean']) or np.isinf(values).any():
        raise ValueError('Expression does not match the saved training scaler')
    result = (values.astype(np.float64) - scaler['mean']) / scaler['scale']
    result[np.isnan(values) | ~scaler['active']] = 0
    result = result.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite standardized expression')
    return result


def save_array(path, writer, *args, **kwargs):
    path = core.local(path)
    path.relative_to(core.ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}-', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle, *args, **kwargs)
            handle.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_scaler(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def ensure_scaler(path, training):
    scaler = fit_scaler(training)
    if not path.is_file():
        save_array(path, np.savez_compressed, **scaler)
    saved = load_scaler(path)
    if saved.keys() != scaler.keys() or any(not np.array_equal(saved[key], scaler[key]) for key in scaler):
        raise RuntimeError(f'Saved scaler differs from the exact training partition: {path}')
    return saved


def checked(name):
    return core.verify_input(core.PACKAGE / name)


def line_hash(values):
    return hashlib.sha256('\n'.join(values).encode()).hexdigest()


class ExpressionProvider:
    """Return ordered standardized matrices while preserving existing ComBat boundaries."""

    def __init__(self, values, registry, genes, job, caches, directory, projection):
        self.values = values
        self.registry = registry.reset_index(drop=True)
        self.genes = genes
        self.job = job
        self.caches = caches
        self.directory = directory
        self.projection = projection
        self.index = {sample: i for i, sample in enumerate(registry.sample_id)}
        self.pooled = None

    def positions(self, ids):
        return np.fromiter((self.index[sample] for sample in ids), dtype=np.int64, count=len(ids))

    def verify_cache(self, tag, train_ids):
        cache = self.caches[tag]
        arm = self.job['correction']
        pooled = arm == 'combat_transductive'
        frame = self.registry if pooled else self.registry.iloc[self.positions(train_ids)]
        expected = frame[['sample_id', 'dataset_id']].reset_index(drop=True).astype(str)
        batches = pd.read_csv(checked(cache['batches.csv']), dtype=str)
        pd.testing.assert_frame_equal(batches, expected)
        audit = core.read_json(checked(cache['audit.json']))
        manifest = audit['r_manifest']
        if (audit['sample_ids'] != expected.sample_id.tolist() or audit['arm'] != arm
                or audit['status'] != 'corrected' or audit['outcomes_used'] is not False
                or audit['heldout_expression_used'] is not pooled or audit['missing_mask_restored'] is not True
                or manifest['engine'] != 'sva::ComBat' or manifest['arm'] != arm
                or manifest['outcome_columns_read'] is not False
                or manifest['heldout_expression_used_in_correction_fit'] is not pooled
                or manifest['heldout_combat_adjusted'] is not pooled
                or manifest['sva_version'] != core.config()['sva_version']
                or manifest['identities'] != {'sample_id_sha256': line_hash(expected.sample_id),
                                              'batch_vector_sha256': line_hash(expected.dataset_id),
                                              'gene_order_sha256': line_hash(self.genes)}):
            raise RuntimeError(f'ComBat audit does not match the requested partition: {cache["marker"]}')
        marker = core.read_json(checked(cache['marker']))
        raw = self.values if pooled else self.values[self.positions(train_ids)]
        if 'genes.json' in cache:
            inputs = marker['inputs']
            inventory = core.input_inventory()
            records = [inventory[str(checked(item['path']))] for item in inputs['source_records']]
            if (marker['identity'] != core.digest(inputs) or records != inputs['source_records']
                    or inputs['panel'] != 'm1000' or inputs['task'] != self.job['task']
                    or core.read_json(checked(cache['genes.json'])) != self.genes):
                raise RuntimeError(f'Pooled transfer source panel differs: {cache["marker"]}')
        else:
            identity = core.digest({'arm': arm, 'ids': expected.to_dict('list'), 'genes': self.genes,
                                    'input': hashlib.sha256(raw.tobytes()).hexdigest(),
                                    'script': core.sha256(core.ROOT / 'scripts/run_sva_combat.R')})
            if marker['identity'] != identity:
                raise RuntimeError(f'LODO ComBat was prepared from different source expression: {cache["marker"]}')
        corrected = np.load(checked(cache['corrected.npy']), mmap_mode='r', allow_pickle=False)
        if corrected.shape != raw.shape or corrected.dtype != np.float32:
            raise RuntimeError(f'Different corrected matrix shape or dtype: {cache["marker"]}')
        for start in range(0, len(raw), 128):
            segment = slice(start, start + 128)
            if (not np.array_equal(np.isnan(raw[segment]), np.isnan(corrected[segment]))
                    or np.isinf(corrected[segment]).any()):
                raise RuntimeError(f'Incorrect ComBat missing-value mask: {cache["marker"]}')

    def raw_pair(self, train_ids, valid_ids, tag):
        if set(train_ids) & set(valid_ids):
            raise ValueError('Expression partitions overlap')
        ti, vi = self.positions(train_ids), self.positions(valid_ids)
        arm = self.job['correction']
        if arm == 'combat_transductive':
            receipt = self.caches['global']
            if self.pooled is None:
                self.pooled = np.load(checked(receipt['corrected.npy']), mmap_mode='r', allow_pickle=False)
            return self.pooled[ti], self.pooled[vi], receipt['marker']
        if arm == 'combat_train_only':
            receipt = self.caches[tag]
            fitted = np.load(checked(receipt['corrected.npy']), mmap_mode='r', allow_pickle=False)
            return fitted, self.values[vi], receipt['marker']
        return self.values[ti], self.values[vi], None

    def scaler_path(self, tag):
        return self.directory / tag / 'scaler.npz'

    def pair(self, train_ids, valid_ids, tag):
        train, valid, receipt = self.raw_pair(train_ids, valid_ids, tag)
        path = self.scaler_path(tag)
        scaler = ensure_scaler(path, train)
        audit = {'route': 'direct', 'correction': self.job['correction'], 'outcomes_used': False,
                 'heldout_expression_used_for_combat': self.job['correction'] == 'combat_transductive',
                 'combat_receipt': receipt, 'projection': self.projection,
                 'scaler': core.record(path), 'scaler_training_id_sha256': line_hash(train_ids),
                 'active_genes': int(scaler['active'].sum())}
        return ({'expression': standardize(train, scaler)}, {'expression': standardize(valid, scaler)}, audit, [])

    def cleanup(self, paths):
        if paths:
            raise ValueError('The projection path does not create temporary token arrays')
