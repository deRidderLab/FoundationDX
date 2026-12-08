#!/usr/bin/env python3
"""Verify queued inputs and fit one random-projection survival head on CPU."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import core, datasets, random_projection as rp, random_projection_design as design, training
from common.splits import assert_partition, inner_plan
from vendor.survival import BilinearCox, cox_partial_likelihood, predict_risk, stratified_cox_partial_likelihood


GATE = core.ROOT / 'provenance/projection_cpu_gate.json'
MAP = core.ROOT / 'provenance/projection.npy'
GENES = core.ROOT / 'provenance/projection_genes.json'


@lru_cache(maxsize=1)
def jobs():
    rows = core.read_json(core.ROOT / 'config/jobs.json')
    design.validate(rows, core.config())
    return rows


@lru_cache(maxsize=1)
def sources():
    return core.read_json(core.ROOT / 'config/random_projection_sources.json')


def fit_directory(job):
    return core.ROOT / job['view'] / 'outputs' / job['job_id']


def partition(job, clinical):
    if job['branch'] == 'lodo':
        train_ids, test_ids = job['train_ids'], job['test_ids']
    else:
        train_ids = clinical.loc[clinical.dataset_id.eq(job['training_dataset']), 'sample_id'].tolist()
        test_ids = clinical.loc[clinical.dataset_id.isin(job['external_datasets']), 'sample_id'].tolist()
    assert_partition(clinical, train_ids, test_ids, protect_groups=job['branch'] == 'lodo')
    indexed = clinical.set_index('sample_id', drop=False)
    return indexed.loc[train_ids].reset_index(drop=True), indexed.loc[test_ids].reset_index(drop=True)


def audit_splits(job, train, test):
    meta = core.read_json(rp.checked(sources()['references'][job['job_id']]))
    expected = []
    for number, a, b in inner_plan(train, job):
        validation = train.iloc[b]
        expected.append({'inner_fold': number, 'train_ids': train.iloc[a].sample_id.tolist(),
                         'validation_ids': validation.sample_id.tolist(),
                         'validation_datasets': sorted(validation.dataset_id.unique()),
                         'validation_groups': sorted(validation.lodo_group_id.unique())})
    ids, target = train.sample_id.tolist(), test.sample_id.tolist()
    actual = meta['job']
    mode = 'stratified_full' if job['branch'] == 'lodo' else 'pooled_full'
    if (actual['job_id'] != job['source_job_id'] or actual['family'] != 'm1000'
            or actual['state'] != 'step558000' or actual['route'] != 'direct'
            or any(actual[key] != job[key] for key in ('task', 'branch', 'correction'))
            or meta['head'] != 'bilinear' or meta['fold'] != 0 or meta['train_ids'] != ids
            or meta['test_ids'] != target or meta['inner_fold_plan'] != expected
            or meta['test_outcomes_used_for_fitting'] or meta['n_training'] != len(train)
            or meta['training_events'] != int(train.event.sum()) or meta['loss_id'] != 'breslow_event_mean_v1'
            or meta['history'][0]['risk_set_mode'] != mode):
        raise RuntimeError(f'Random-projection partitions differ from the published M1000 fit: {job["job_id"]}')
    return expected, core.digest({'train': ids, 'test': target, 'inner': expected})


def numerical_parity():
    import torch

    torch.manual_seed(456)
    projection = rp.draw_projection(7)
    x = torch.arange(42, dtype=torch.float64).reshape(6, 7) / 23.0
    explicit = BilinearCox.build(7, design.DIMENSIONS, 4).double()
    contracted = BilinearCox.build(7, design.DIMENSIONS, 4, gene_projection=projection).double()
    contracted.load_state_dict(explicit.state_dict(), strict=True)
    tokens = x[:, :, None] * torch.from_numpy(projection).double()
    expected, observed = explicit(tokens), contracted(x)
    torch.testing.assert_close(observed, expected, atol=1e-12, rtol=1e-10)
    time = torch.tensor([3., 4., 2., 1., 5., 3.], dtype=torch.float64)
    event = torch.tensor([1., 0., 1., 1., 0., 1.], dtype=torch.float64)
    strata = ['a', 'a', 'b', 'b', 'b', 'b']
    for loss_rule in (cox_partial_likelihood,
                      lambda risk, t, e: stratified_cox_partial_likelihood(risk, t, e, strata)):
        a, b = loss_rule(expected, time, event), loss_rule(observed, time, event)
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-10)
        first = torch.autograd.grad(a, tuple(explicit.parameters()), retain_graph=True)
        second = torch.autograd.grad(b, tuple(contracted.parameters()), retain_graph=True)
        torch.testing.assert_close(second, first, atol=1e-12, rtol=1e-10)


@lru_cache(maxsize=1)
def verified_gate():
    core.verify_launch_seal()
    value = core.read_json(GATE)
    if (value['status'] != 'passed' or value['code_identity'] != core.code_identity()
            or value['recipe'] != core.config()['random_projection'] or value['fit_counts'] != design.FITS
            or set(value['splits']) != {job['job_id'] for job in jobs()}
            or value['numerical_parity'] != 'explicit_token_scores_pooled_and_stratified_breslow_gradients'):
        raise RuntimeError('Invalid random-projection CPU preflight receipt')
    if core.check_record(value['projection']) != MAP or core.check_record(value['genes']) != GENES:
        raise RuntimeError('Invalid random-projection artifact paths')
    return value


def identity(job, gate):
    return core.digest({'job': job, 'code': gate['code_identity'], 'recipe': gate['recipe'],
                        'projection': gate['projection'], 'split': gate['splits'][job['job_id']]})


def load_inputs(task):
    values, registry, genes = datasets.load_task(task, 'm1000')
    clinical = datasets.labels(task)
    indexed = clinical.set_index('sample_id')
    if (values.dtype != np.float32 or values.shape != (len(registry), design.GENES)
            or len(genes) != design.GENES or len(set(genes)) != design.GENES
            or set(registry.sample_id) != set(indexed.index) or indexed.index.duplicated().any()
            or registry.dataset_id.tolist() != indexed.loc[registry.sample_id, 'dataset_id'].tolist()
            or np.isinf(values).any()):
        raise ValueError(f'Unexpected ordered expression or outcome registry: {task}')
    return values, registry, genes, clinical


def prepare():
    core.verify_launch_seal()
    for path in core.input_inventory():
        core.verify_input(path)
    if not GATE.is_file():
        numerical_parity()
        splits, canonical, prediction_counts = {}, None, dict.fromkeys(design.VIEWS, 0)
        for task in design.TASKS:
            values, registry, genes, clinical = load_inputs(task)
            if canonical is None:
                canonical = genes
            if canonical != genes:
                raise RuntimeError(f'Different ordered projection gene panel: {task}')
            for job in (job for job in jobs() if job['task'] == task):
                train, test = partition(job, clinical)
                inner, split = audit_splits(job, train, test)
                splits[job['job_id']] = split
                prediction_counts[job['view']] += len(test)
                caches = sources()['combat'].get(job['job_id'], {})
                training_ids = train.sample_id.tolist()
                if job['correction'] == 'combat_train_only':
                    partitions = {f'fold0_inner{row["inner_fold"]}': row['train_ids'] for row in inner}
                    partitions['fold0_outer'] = training_ids
                else:
                    partitions = {'global': training_ids} if job['correction'] == 'combat_transductive' else {}
                if set(caches) != set(partitions):
                    raise RuntimeError(f'Missing correction for a locked partition: {job["job_id"]}')
                provider = rp.ExpressionProvider(values, registry, genes, job, caches, None, None)
                for tag, ids in partitions.items():
                    provider.verify_cache(tag, ids)
            print(f'Authenticated source matrices and ordered splits for {task}', flush=True)
        if prediction_counts != design.PREDICTIONS:
            raise RuntimeError('Incorrect locked prediction counts')
        projection = rp.draw_projection(design.GENES)
        if MAP.is_file() and not np.array_equal(np.load(MAP, allow_pickle=False), projection):
            raise RuntimeError('Existing fixed projection differs from the sealed recipe')
        if GENES.is_file() and core.read_json(GENES) != canonical:
            raise RuntimeError('Existing projection gene order differs from the sealed inputs')
        if not MAP.is_file():
            rp.save_array(MAP, np.save, projection, allow_pickle=False)
        if not GENES.is_file():
            core.atomic_json(GENES, canonical)
        core.atomic_json(GATE, {'status': 'passed', 'code_identity': core.code_identity(),
                                'recipe': core.config()['random_projection'], 'rng': 'NumPy PCG64 unit row RMS Gaussian',
                                'numerical_parity': 'explicit_token_scores_pooled_and_stratified_breslow_gradients',
                                'projection': core.record(MAP), 'genes': core.record(GENES), 'splits': splits,
                                'fit_counts': design.FITS})
    gate = verified_gate()
    completed = sum(core.is_complete(fit_directory(job), identity(job, gate)) for job in jobs())
    print(f'Projection CPU gate passed. Verified {completed}/{design.COUNTS["fits"]} existing final fits.', flush=True)


def check_prediction_replay(job, provider, projection, train, test, folder):
    import torch

    ids, target = train.sample_id.tolist(), test.sample_id.tolist()
    _, raw, _ = provider.raw_pair(ids, target, 'fold0_outer')
    values = rp.standardize(raw, rp.load_scaler(provider.scaler_path('fold0_outer')))
    meta = core.read_json(folder / 'fit_meta.json')
    model = training.build('bilinear', meta['selected'], values, meta['final_seed'], job, gene_projection=projection)
    model.load_state_dict(torch.load(folder / 'head.pt', map_location='cpu', weights_only=True), strict=True)
    saved = pd.read_csv(folder / 'predictions.csv', dtype={'sample_id': str}, float_precision='round_trip')
    if saved.sample_id.tolist() != target or not saved.fold.eq(0).all():
        raise RuntimeError(f'Unexpected held-out scores: {folder}')
    np.testing.assert_allclose(predict_risk(model, values, device='cpu', chunk_size=16), saved.risk, rtol=1e-6, atol=1e-6)


def fit(index):
    gate = verified_gate()
    if not 0 <= index < len(jobs()):
        raise ValueError('Invalid random-projection fit index')
    job = jobs()[index]
    output = fit_directory(job)
    ident = identity(job, gate)
    if core.is_complete(output, ident):
        print(f'Reused authenticated fit {job["job_id"]}', flush=True)
        return
    values, registry, genes, clinical = load_inputs(job['task'])
    if genes != core.read_json(GENES):
        raise ValueError('Prepared gene order differs from the fixed projection')
    projection = np.load(MAP, allow_pickle=False)
    train, test = partition(job, clinical)
    inner, split = audit_splits(job, train, test)
    if split != gate['splits'][job['job_id']]:
        raise RuntimeError(f'Partition changed after preflight: {job["job_id"]}')
    provider = rp.ExpressionProvider(values, registry, genes, job, sources()['combat'].get(job['job_id'], {}),
                                     output / 'features', gate['projection'])
    training.fit_unit(job, train, test.sample_id.tolist(), provider, output / 'fits', ident, 'cpu',
                      gene_projection=projection)
    head = output / 'fits/bilinear'
    check_prediction_replay(job, provider, projection, train, test, head)
    tags = [f'fold0_inner{row["inner_fold"]}' for row in inner] + ['fold0_outer']
    scalers = [provider.scaler_path(tag) for tag in tags]
    core.complete(output, ident, [head / 'complete.json', *scalers], job=job, head_fits=1,
                  saved_head_and_scaler_replay=True)
    print(f'Verified {job["job_id"]} and its {len(test)} held-out scores', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    worker = sub.add_parser('fit')
    worker.add_argument('--index', required=True, type=int)
    args = parser.parse_args()
    core.require_slurm()
    import torch
    torch.set_num_threads(1)
    if args.command == 'prepare':
        prepare()
    else:
        fit(args.index)


if __name__ == '__main__':
    main()
