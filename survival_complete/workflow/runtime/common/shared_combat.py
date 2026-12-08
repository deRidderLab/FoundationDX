"""One sealed, outcome-blind ComBat matrix per transfer task and panel."""

from functools import lru_cache
import fcntl
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

from . import core
from .datasets import inventory, load_task
from .inputs import FeatureProvider, combat


TASKS = ('melanoma', 'soft_tissue_sarcoma', 'breast', 'colon')
PANELS = ('m1000', 'native')
ARM = 'combat_transductive'
SCOPES = tuple((task, panel) for task in TASKS for panel in PANELS)
ARTIFACTS = ('corrected.npy', 'batches.csv', 'genes.json', 'audit.json',
             'combat_manifest.json', 'gene_variance_audit.csv',
             'gene_imputation_medians.csv', 'batch_counts.csv', 'R.out', 'R.err')


def _scope(index):
    cfg = core.config()
    if cfg.get('design') != 'tcga-external' or tuple(cfg['tasks']) != TASKS:
        raise ValueError('Shared ComBat requires the sealed TCGA external design')
    if type(index) is not int or not 0 <= index < len(SCOPES):
        raise ValueError('Shared ComBat index must be 0–7')
    return SCOPES[index]


def completion_path(index):
    task, panel = _scope(index)
    return core.local(core.ROOT / 'combat' / task / panel / 'complete.json')


def _panel_inputs(index):
    task, panel = _scope(index)
    family = 'm1000' if panel == 'm1000' else 'penalized_cox'
    registered = core.input_inventory()
    batch_counts, records = {}, []
    for item in inventory(task):
        dataset = item['dataset_id']
        if dataset in batch_counts or item['n'] < 2:
            raise RuntimeError(f'Invalid shared ComBat batch in {task}: {dataset}')
        batch_counts[dataset] = item['n']
        base = core.cohort_input_directory(task, dataset, family)
        for name in ('expression.npy', 'samples.csv', 'genes.json', 'preprocessing.json'):
            path = core.local(base / name)
            if str(path) not in registered:
                raise RuntimeError(f'Unregistered shared ComBat input: {path}')
            records.append(registered[str(path)])
    if len(batch_counts) < 2:
        raise RuntimeError(f'Shared ComBat requires at least two batches: {task}')
    return {
        'task': task, 'panel': panel, 'family': family, 'arm': ARM,
        'batch_counts': batch_counts, 'source_records': records,
        'scope': 'all_locked_train_and_external_expression_together',
        'heldout_expression_used': True, 'outcomes_used': False,
        'sva_version': core.config()['sva_version'],
        'r_script_sha256': core.sha256(core.ROOT / 'scripts/run_sva_combat.R'),
        'cpu_gate_sha256': core.sha256(core.ROOT / 'provenance/cpu_gate.json'),
        'code_identity': core.code_identity(),
    }


@lru_cache(maxsize=128)
def _artifact_hash(path, signature):
    # Reuse verified digests within the process only while file identity is stable.
    return core.sha256(path)


def _verify_artifacts(directory, records):
    if len(records) != len(ARTIFACTS):
        raise RuntimeError(f'Incomplete shared ComBat artifact inventory: {directory}')
    names = set()
    for item in records:
        path = core.local(core.PACKAGE / item['path'])
        if path.parent != directory or path.name not in ARTIFACTS or path.name in names:
            raise RuntimeError(f'Wrong shared ComBat artifact: {path}')
        names.add(path.name)
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if stat.st_size != item['bytes'] or _artifact_hash(path, signature) != item['sha256']:
            raise RuntimeError(f'Shared ComBat artifact identity changed: {path}')


def verify_index(index):
    path = completion_path(index)
    if not path.is_file():
        raise RuntimeError(f'Missing pooled ComBat cache: {path}')
    inputs = _panel_inputs(index)
    marker = core.read_json(path)
    if (marker.get('status') != 'complete' or marker.get('identity') != core.digest(inputs)
            or marker.get('code_identity') != inputs['code_identity'] or marker.get('inputs') != inputs):
        raise RuntimeError(f'Conflicting pooled ComBat cache: {path}')
    _verify_artifacts(path.parent, marker['artifacts'])
    return path


def verify_job(job):
    if core.config().get('design') != 'tcga-external' or job['correction'] == 'none':
        return None
    family = job['family']
    if (job['branch'] != 'external' or job['correction'] != ARM
            or family not in {'m1000', 'penalized_cox', 'bulkformer', 'bulkrnabert'}):
        raise ValueError('Invalid corrected TCGA external job')
    panel = 'm1000' if family == 'm1000' else 'native'
    route = 'direct' if panel == 'm1000' else 'native_source_coordinate'
    if job['route'] != route:
        raise ValueError('Pooled ComBat requires direct expression on the expected panel')
    return verify_index(SCOPES.index((job['task'], panel)))


def _batches(registry):
    batches = registry[['sample_id', 'dataset_id']].copy().reset_index(drop=True)
    if batches.isna().any().any() or batches.sample_id.duplicated().any():
        raise RuntimeError('Invalid sample/batch identities for shared ComBat')
    return batches.astype(str)


def _line_hash(values):
    return hashlib.sha256('\n'.join(values).encode()).hexdigest()


def _validate_output(values, result, batches, genes, audit, settings):
    manifest = audit['r_manifest']
    identities = {
        'sample_id_sha256': _line_hash(batches.sample_id),
        'batch_vector_sha256': _line_hash(batches.dataset_id),
        'gene_order_sha256': _line_hash(genes),
    }
    if (audit.get('status') != 'corrected' or audit.get('outcomes_used') is not False
            or audit.get('heldout_expression_used') is not True
            or audit.get('sample_ids') != batches.sample_id.tolist()
            or audit.get('missing_mask_restored') is not True
            or manifest.get('engine') != 'sva::ComBat' or manifest.get('arm') != ARM
            or manifest.get('status') != 'complete' or manifest.get('sva_version') != settings['sva_version']
            or manifest.get('outcome_columns_read') is not False
            or manifest.get('heldout_expression_used_in_correction_fit') is not True
            or manifest.get('heldout_combat_adjusted') is not True
            or manifest.get('n_samples') != len(batches)
            or manifest.get('n_batches') != len(settings['batch_counts'])
            or manifest.get('n_genes') != len(genes)
            or manifest.get('identities') != identities):
        raise RuntimeError('Shared ComBat audit disagrees with the sealed all-cohort correction')
    if result.shape != values.shape or result.dtype != np.float32:
        raise RuntimeError('Shared ComBat changed the dimensions or storage dtype')
    for start in range(0, len(batches), 128):
        original = values[start:start + 128]
        corrected = result[start:start + 128]
        if (np.isinf(original).any() or np.isinf(corrected).any()
                or not np.array_equal(np.isnan(original), np.isnan(corrected))):
            raise RuntimeError('Shared ComBat changed the original missing-value mask')


def _prepare_payload(index, destination, settings):
    task = settings['task']
    for item in settings['source_records']:
        path = core.verify_input(core.PACKAGE / item['path'])
        if (task == 'soft_tissue_sarcoma' and settings['panel'] == 'm1000'
                and path.name == 'preprocessing.json' and path.parent.parent.name == 'TCGA_SARC'):
            metadata = core.read_json(path)
            if (path.parent.name != 'm1000_canonical_v2'
                    or metadata.get('source') != 'canonical_TCGA_SARC_native_matrix_reindexed_to_M1000_panel'
                    or metadata.get('native_affine_applied') is not False
                    or metadata.get('outcomes_used_for_expression_transformation') is not False):
                raise RuntimeError('Unverified corrected TCGA-SARC M1000 input')
    values, registry, genes = load_task(task, settings['family'])
    batches = _batches(registry)
    if (dict(batches.dataset_id.value_counts()) != settings['batch_counts']
            or values.shape != (len(batches), len(genes)) or len(genes) != len(set(genes))):
        raise RuntimeError('Shared ComBat expression, roster, or gene order differs')
    with tempfile.TemporaryDirectory(prefix=f'.{destination.name}-', dir=destination.parent) as temporary:
        payload = Path(temporary) / 'payload'
        try:
            result, audit = combat(values, batches, payload, ARM, genes)
            _validate_output(values, result, batches, genes, audit, settings)
            core.atomic_json(payload / 'genes.json', genes)
            records = []
            for name in ARTIFACTS:
                item = core.record(payload / name)
                records.append({**item, 'path': str((destination / name).relative_to(core.PACKAGE))})
            # The interchange CSVs are reproducible from the sealed source inputs
            # and code. Keep the audited corrected matrix and small R receipts.
            for name in ('expression.csv', 'expression_combat.csv.gz'):
                (payload / name).unlink()
            core.atomic_json(payload / 'complete.json', {
                'status': 'complete', 'identity': core.digest(settings),
                'code_identity': settings['code_identity'], 'inputs': settings, 'artifacts': records,
            })
            payload.rename(destination)
        except Exception:
            for name, stream in (('R.err', sys.stderr), ('R.out', sys.stdout)):
                log = payload / name
                if log.is_file():
                    print(f'{name}:', *log.read_text(errors='replace').splitlines()[-12:],
                          sep='\n', file=stream, flush=True)
            raise
    return verify_index(index)


def prepare_index(index):
    path = completion_path(index)
    destination = path.parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = core.local(destination.with_suffix('.lock'))
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return verify_index(index)
        if destination.exists():
            raise RuntimeError(f'Incomplete shared ComBat directory conflicts with preparation: {destination}')
        return _prepare_payload(index, destination, _panel_inputs(index))


def _read_matrix(marker, registry, genes):
    directory = marker.parent
    saved_genes = core.read_json(directory / 'genes.json')
    if list(genes) != saved_genes:
        raise RuntimeError('Shared ComBat gene order differs from the model input')
    batches = pd.read_csv(directory / 'batches.csv', dtype=str, keep_default_na=False)
    requested = _batches(registry)
    if list(batches.columns) != ['sample_id', 'dataset_id'] or batches.sample_id.duplicated().any():
        raise RuntimeError('Invalid shared ComBat batch registry')
    matrix = np.load(directory / 'corrected.npy', mmap_mode='r', allow_pickle=False)
    if matrix.shape != (len(batches), len(saved_genes)) or matrix.dtype != np.float32:
        raise RuntimeError('Invalid shared ComBat matrix shape or dtype')
    if batches.equals(requested):
        return matrix
    positions = pd.Index(batches.sample_id).get_indexer(requested.sample_id)
    if (np.any(positions < 0)
            or batches.dataset_id.iloc[positions].tolist() != requested.dataset_id.tolist()):
        raise RuntimeError('Shared ComBat cache has wrong sample or batch identities')
    return matrix[positions]


def corrected_values(job, registry, genes):
    marker = verify_job(job)
    if marker is None:
        raise ValueError('No shared ComBat input for the requested job')
    return _read_matrix(marker, registry, genes), core.record(marker)


class _SharedFeatureProvider(FeatureProvider):
    def __init__(self, corrected, registry, job, encoder, directory, genes, receipt):
        super().__init__(corrected, registry, job, encoder, directory, genes)
        self.static_audit = {
            'route': job['route'], 'correction': ARM, 'reference_policy': None,
            'bridge_uses_evaluation_expression': False, 'outcomes_used': False,
            'combat_status': 'corrected', 'heldout_expression_used': True,
            'shared_combat_receipt': receipt,
        }

    def pair(self, train_ids, valid_ids, tag):
        if set(train_ids) & set(valid_ids):
            raise ValueError('Train/evaluation patient overlap')
        ti = [self.lookup[s] for s in train_ids]
        vi = [self.lookup[s] for s in valid_ids]
        if self.static is None:
            self.static = self.encoder.extract(self.values, self.registry.sample_id.tolist(),
                                               self.directory / 'tokens_global', self.static_audit)
        return ({key: np.asarray(values[ti]) for key, values in self.static.items()},
                {key: np.asarray(values[vi]) for key, values in self.static.items()},
                dict(self.static_audit), [])


def feature_provider(values, registry, job, encoder, directory, genes):
    marker = verify_job(job)
    if marker is None:
        return FeatureProvider(values, registry, job, encoder, directory, genes)
    corrected = _read_matrix(marker, registry, genes)
    return _SharedFeatureProvider(corrected, registry, job, encoder, directory, genes, core.record(marker))
