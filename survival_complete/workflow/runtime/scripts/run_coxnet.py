#!/usr/bin/env python3
"""Prepare and fit the fixed-penalty raw-expression Coxnet units."""

import argparse
from collections import Counter, defaultdict
import fcntl
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import core, coxnet_model, datasets
from common.splits import assert_partition
from vendor.preprocessing import FoldRawPreprocessor


MODEL = 'raw_coxnet_fixed'
LOSS = 'coxnet_pooled_breslow_sample_mean'


@lru_cache(maxsize=1)
def sources():
    return core.read_json(core.ROOT / 'config/coxnet_sources.json')


def checked(relative):
    return core.verify_input(core.PACKAGE / relative)


def jobs():
    return core.read_json(core.ROOT / 'config/jobs.json')


def versions():
    result = {key: version(key) for key in ('scikit-survival', 'scikit-learn', 'numpy', 'scipy', 'pandas')}
    if result['scikit-survival'] != core.config()['coxnet']['sksurv_version']:
        raise RuntimeError(f"Unexpected scikit-survival version {result['scikit-survival']}")
    return {'python': sys.version.split()[0], **result}


def tcga_path(cancer, filename):
    return checked(sources()['tcga'][cancer] + '/' + filename)


@lru_cache(maxsize=32)
def tcga_labels(cancer):
    clinical = pd.read_csv(tcga_path(cancer, 'labels.csv'), dtype={'sample_id': str, 'patient_id': str},
                           float_precision='round_trip')
    assignments = pd.read_csv(tcga_path(cancer, 'fold_assignments.csv'), dtype={'patient_id': str},
                              float_precision='round_trip')
    if (clinical.patient_id.duplicated().any() or set(assignments['fold']) != set(range(1, 6))
            or set(assignments['split']) != {'train', 'test'}
            or assignments.duplicated(['fold', 'patient_id']).any()):
        raise ValueError(f'Invalid saved patient folds for {cancer}')
    if {'event', 'time'} <= set(assignments):
        expected = clinical.set_index('patient_id').loc[assignments.patient_id, ['event', 'time']]
        np.testing.assert_array_equal(assignments[['event', 'time']].to_numpy(), expected.to_numpy())
    return clinical, assignments


@lru_cache(maxsize=4)
def cohort_labels(task):
    return datasets.labels(task)


def partition(job):
    """Return the training outcomes and the held-out rows in the saved order."""
    branch = job['branch']
    if branch == 'tcga':
        clinical, assignments = tcga_labels(job['cancer'])
        indexed = clinical.set_index('patient_id')
        fold = assignments[assignments.fold.eq(job['fold'])]
        train, target = (indexed.loc[fold.loc[fold.split.eq(part), 'patient_id'], 'sample_id'].tolist()
                         for part in ('train', 'test'))
    else:
        clinical = cohort_labels(job['task'])
        if branch == 'lodo':
            train, target = job['train_ids'], job['test_ids']
        else:
            train = clinical.loc[clinical.dataset_id.eq(job['training_dataset']), 'sample_id'].tolist()
            target = clinical.loc[clinical.dataset_id.isin(job['external_datasets']), 'sample_id'].tolist()
    assert_partition(clinical, train, target, protect_groups=branch == 'lodo')
    indexed = clinical.set_index('sample_id', drop=False)
    training, heldout = indexed.loc[train], indexed.loc[target]
    if branch == 'lodo' and (set(heldout.lodo_group_id) != {job['heldout_group']}
                             or set(heldout.dataset_id) != set(job['heldout_datasets'])):
        raise ValueError(f"Unexpected held-out cohorts for {job['job_id']}")
    if branch == 'external' and set(heldout.dataset_id) != set(job['external_datasets']):
        raise ValueError(f"Unexpected external population for {job['job_id']}")
    if not clinical.event.isin([0, 1]).all() or not np.isfinite(clinical.time).all() or clinical.time.lt(0).any():
        raise ValueError('Invalid survival labels')
    if not len(heldout) or not training.event.sum():
        raise ValueError(f"Empty test population or no training events for {job['job_id']}")
    return training, heldout


def _indices(registry, ids):
    index = pd.Index(registry.sample_id)
    positions = index.get_indexer(ids)
    if np.any(positions < 0):
        raise ValueError('A locked split sample is missing from its native matrix')
    return positions


def features(job, train, target):
    if job['branch'] == 'tcga':
        cancer = job['cancer']
        registry = pd.read_csv(tcga_path(cancer, 'samples.csv'), dtype={'sample_id': str})
        values = np.load(tcga_path(cancer, 'native.npy'), mmap_mode='r', allow_pickle=False)
        genes = core.read_json(tcga_path(cancer, 'native_genes.json'))
    else:
        values, registry, genes = datasets.load_task(job['task'], 'penalized_cox')
    whole = pd.concat([train, target], ignore_index=True).set_index('sample_id')
    if (values.shape != (len(registry), len(genes)) or len(genes) != len(set(genes))
            or registry.sample_id.duplicated().any() or set(registry.sample_id) != set(whole.index)
            or registry.dataset_id.tolist() != whole.loc[registry.sample_id, 'dataset_id'].tolist()):
        raise ValueError(f"Unexpected native registry or feature schema for {job['job_id']}")
    lodo = job['branch'] == 'lodo'
    if lodo:
        meta = core.read_json(checked(sources()['lodo_gene_meta'][job['job_id']]))
        if genes != meta['feature_gene_order'] or meta['train_ids'] != train.sample_id.tolist() or meta['test_ids'] != target.sample_id.tolist():
            raise ValueError(f"Native LODO schema or population differs from the source fit: {job['job_id']}")
    ti, vi = _indices(registry, train.sample_id), _indices(registry, target.sample_id)
    audit = {'arm': job['correction'], 'outcomes_used': False, 'heldout_expression_used': False}
    if job['correction'] == 'none':
        return values[ti], values[vi], genes, audit
    record = sources()['combat'][job['job_id']]
    marker = checked(record['marker'])
    source = core.read_json(checked(record['audit.json']))
    pooled = job['correction'] == 'combat_transductive'
    if (source['arm'] != job['correction'] or source['status'] != 'corrected'
            or source['outcomes_used'] is not False or source['heldout_expression_used'] is not pooled
            or source['missing_mask_restored'] is not True):
        raise RuntimeError(f'Incorrect correction scope in {marker}')
    corrected = np.load(checked(record['corrected.npy']), mmap_mode='r', allow_pickle=False)
    batches = pd.read_csv(checked(record['batches.csv']), dtype=str, keep_default_na=False)
    expected = (registry if pooled else train)[['sample_id', 'dataset_id']].reset_index(drop=True)
    if (not batches.equals(expected) or corrected.shape != (len(batches), len(genes))
            or corrected.dtype != np.float32 or (not lodo and core.read_json(checked(record['genes.json'])) != genes)):
        raise ValueError(f'Mismatched corrected matrix rows or gene order in {marker}')
    audit.update({'receipt': record['marker'], 'heldout_expression_used': pooled,
                  'missing_mask_restored': True, 'n_batches': source['n_batches']})
    return (corrected[ti], corrected[vi], genes, audit) if pooled else (corrected, values[vi], genes, audit)


def partition_identity(train, target):
    return core.digest({'train': train.sample_id.tolist(), 'test': target.sample_id.tolist()})


def verified_preparation():
    path = core.ROOT / 'provenance/coxnet_prepared.json'
    prepared = core.read_json(path)
    if (prepared['status'] != 'passed' or prepared['code_identity'] != core.code_identity()
            or prepared['software'] != versions() or len(prepared['splits']) != 172):
        raise RuntimeError('Fixed Coxnet preparation does not match the sealed run')
    return prepared


def identity(job, prepared):
    return core.digest({'code': core.code_identity(), 'job': job, 'software': prepared['software'],
                        'split': prepared['splits'][job['job_id']]})


def fit_directory(job):
    return core.ROOT / job['view'] / 'outputs' / job['job_id']


def prepare():
    software = versions()
    for file in core.input_inventory().values():
        core.check_record(file)
    schedule = jobs()
    if Counter(job['view'] for job in schedule) != sources()['fit_counts']:
        raise RuntimeError('Unexpected fixed Coxnet fit inventory')
    splits = {}
    tcga_test = defaultdict(list)
    for job in schedule:
        train, target = partition(job)
        splits[job['job_id']] = partition_identity(train, target)
        if job['branch'] == 'tcga':
            tcga_test[job['cancer']].extend(target.sample_id.tolist())
    for cancer, observed in tcga_test.items():
        clinical, _ = tcga_labels(cancer)
        if Counter(observed) != Counter(clinical.sample_id):
            raise ValueError(f'Missing or repeated TCGA held-out predictions for {cancer}')
    if len(tcga_test) != 25 or len(tcga_test['SKCM']) != 454:
        raise ValueError('Expected 25 cancers including expanded SKCM')
    path = core.ROOT / 'provenance/coxnet_prepared.json'
    prepared = {'status': 'passed', 'code_identity': core.code_identity(), 'software': software, 'splits': splits}
    if path.exists() and core.read_json(path) != prepared:
        raise RuntimeError('Prepared input membership or environment changed on resume')
    for job in schedule:
        core.is_complete(fit_directory(job), identity(job, prepared))
    core.atomic_json(path, prepared)
    print(f'Authenticated {len(schedule)} fixed Coxnet splits and their input receipts', flush=True)


def fit_job(job):
    prepared = verified_preparation()
    ident = identity(job, prepared)
    directory = core.local(fit_directory(job))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.fit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if core.is_complete(directory, ident):
            print(f"Reused {job['job_id']}", flush=True)
            return
        train, target = partition(job)
        if partition_identity(train, target) != prepared['splits'][job['job_id']]:
            raise RuntimeError('Fit split differs from the prepared split')
        values, heldout, genes, audit = features(job, train, target)
        if np.isinf(values).any() or np.isinf(heldout).any():
            raise ValueError('Infinite native expression')
        preprocess = FoldRawPreprocessor().fit(values)
        training = preprocess.transform(values)
        del values
        model, convergence = coxnet_model.fit(training, train.time, train.event, core.config()['coxnet'])
        del training
        indices, scaler = preprocess.selected_indices, preprocess.scaler
        artifact = directory / 'head.npz'
        np.savez_compressed(artifact, indices=indices, genes=np.asarray(genes)[indices],
                            medians=preprocess.medians, mean=scaler.mean_, scale=scaler.scale_,
                            coefficients=model.coef_[:, 1], offset=model.offset_[1])
        risk = model.predict(preprocess.transform(heldout), alpha=convergence['alpha'])
        if not np.isfinite(risk).all():
            raise RuntimeError('Nonfinite held-out risk')
        np.testing.assert_allclose(coxnet_model.replay(heldout, artifact), risk, rtol=1e-10, atol=1e-10)
        predictions = directory / 'predictions.csv'
        pd.DataFrame({'sample_id': target.sample_id.to_numpy(), 'fold': job['fold'], 'risk': risk}).to_csv(predictions, index=False)
        metadata = directory / 'fit_meta.json'
        core.atomic_json(metadata, {'job': job, 'model': MODEL, 'loss_id': LOSS, 'risk_sets': 'pooled',
                                   'prediction_replay': True, 'test_outcomes_used_for_fitting': False,
                                   'inner_cv': False, 'convergence': convergence, 'input_audit': audit,
                                   'n_training': len(train), 'training_events': int(train.event.sum()),
                                   'source_genes': len(genes), 'retained_genes': len(indices),
                                   'software': prepared['software'], 'split_identity': partition_identity(train, target)})
        core.complete(directory, ident, [artifact, predictions, metadata], job=job, head_fits=1)
        print(f"{job['job_id']}: {len(target)} held-out risks, {convergence['nonzero_genes']} nonzero genes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'fit'))
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    core.require_slurm()
    if args.stage == 'prepare':
        prepare()
    else:
        schedule = jobs()
        if args.index is None or not 0 <= args.index < len(schedule):
            parser.error('--index must identify one scheduled fit')
        fit_job(schedule[args.index])


if __name__ == '__main__':
    main()
