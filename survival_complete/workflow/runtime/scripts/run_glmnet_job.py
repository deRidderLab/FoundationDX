#!/usr/bin/env python3
"""Fit the two raw-Cox baselines on CPU with sealed inputs and unchanged splits."""
from pathlib import Path
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.core import (ROOT, config, read_json, atomic_json, job_identity, require_slurm,
    authenticate_job_inputs, output_directory, is_complete, complete, digest, sha256, code_identity,
    verify_cpu_gate)
from common.datasets import load_task, labels
from common.splits import assert_partition, inner_plan
from common.shared_combat import feature_provider
from common.transfer_design import DESIGN
from common.skcm_design import DESIGN as SKCM_DESIGN
from common.baselines import BaselineEncoder


def write_partition(directory, train, target, training_labels, target_ids, genes, *, stratified,
                    validation_labels=None, inner_fold=0, master_directory=None):
    directory.mkdir(parents=True, exist_ok=True)
    if set(training_labels.sample_id) & set(target_ids):
        raise RuntimeError('Training/scoring identity overlap')
    specification = {}
    for key, values in [('train', train), ('target', target)]:
        values = np.asarray(values, dtype='<f8')
        path = directory / f'{key}.bin'
        values.tofile(path)
        specification[key] = {'path': str(path), 'nrow': values.shape[0], 'ncol': values.shape[1]}
    training_labels.to_csv(directory / 'train_labels.csv', index=False)
    pd.DataFrame({'sample_id': target_ids}).to_csv(directory / 'target_ids.csv', index=False)
    atomic_json(directory / 'genes.json', genes)
    specification.update(train_labels=str(directory / 'train_labels.csv'), target_ids=str(directory / 'target_ids.csv'),
        genes=str(directory / 'genes.json'), stratified=stratified, inner_fold=inner_fold)
    if validation_labels is not None:
        validation_labels.to_csv(directory / 'validation_labels.csv', index=False)
        specification['validation_labels'] = str(directory / 'validation_labels.csv')
    if master_directory is not None:
        specification['master_directory'] = str(master_directory)
    atomic_json(directory / 'partition.json', specification)
    return directory / 'partition.json'


def run_r(mode, partition, destination, extra=None, *, unit_identity, job=None):
    destination.mkdir(parents=True, exist_ok=True)
    manifest = read_json(partition)
    inputs = [Path(manifest[key]['path']) for key in ('train', 'target')]
    inputs += [Path(manifest[key]) for key in ('train_labels', 'target_ids', 'genes')]
    if 'validation_labels' in manifest:
        inputs.append(Path(manifest['validation_labels']))
    if extra is not None:
        inputs.append(Path(extra))
    phase_identity = digest({'unit': unit_identity, 'mode': mode, 'partition': manifest,
                             'inputs': {str(p.relative_to(ROOT)): sha256(p) for p in inputs}})
    if is_complete(destination / 'stage', phase_identity):
        print('Reused authenticated R stage:', mode, destination.name, flush=True)
        return
    # Native-time stages are not compatible with this time-safe refit. Only
    # completion markers from this exact new code/data identity may be reused.
    command = [config()['rscript'], str(ROOT / 'scripts/glmnet_partition.R'), mode,
               str(partition), str(destination), str(ROOT / 'config/glmnet.json')]
    if extra is not None:
        command.append(str(extra))
    with (destination / f'{mode}.out').open('w') as out, (destination / f'{mode}.err').open('w') as err:
        subprocess.run(command, check=True, stdout=out, stderr=err,
                       env={**os.environ, 'M1000_GLMNET_DIAGNOSTICS': str(destination)})
    complete(destination / 'stage', phase_identity,
             sorted(p for p in destination.rglob('*') if p.is_file()
                    and not p.is_relative_to(destination / 'stage') and p.name != 'complete.json'))


def retire_matrices(partition):
    # Only disposable binary materializations are removed; contracts, paths,
    # fitted R objects, diagnostics and predictions remain replayable.
    data = read_json(partition)
    for name in ('train', 'target'):
        path = Path(data[name]['path'])
        path.resolve().relative_to(ROOT.resolve())
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, required=True)
    args = parser.parse_args()
    require_slurm()
    cfg = config()
    transfer = cfg.get('design') == DESIGN
    skcm = cfg.get('design') == SKCM_DESIGN
    jobs = read_json(ROOT / 'config/jobs.json')
    raw_indices = [i for i, job in enumerate(jobs) if job['family'] == 'penalized_cox']
    raw_count = 1 if skcm else 6 if transfer else 41
    if args.index not in raw_indices or len(raw_indices) != raw_count:
        raise RuntimeError(f'Only the {raw_count} raw-expression jobs belong to this CPU array')
    verify_cpu_gate()
    job = jobs[args.index]
    if skcm:
        from run_skcm_cox import run
        run(job)
        return
    authenticate_job_inputs(job)
    identity = job_identity(job)
    out = output_directory(job)
    if is_complete(out, identity):
        print('Reused authenticated glmnet unit:', job['job_id'], flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    started = out / 'started.json'
    if started.exists() and read_json(started)['identity'] != identity:
        raise RuntimeError('Partial unit belongs to different code/data')
    atomic_json(started, {'identity': identity, 'job': job})
    values, registry, genes = load_task(job['task'], 'penalized_cox')
    clinical = labels(job['task'])
    if set(registry.sample_id) != set(clinical.sample_id):
        raise RuntimeError('Native expression and clinical populations differ')
    if job['branch'] == 'lodo':
        train = clinical.set_index('sample_id', drop=False).loc[job['train_ids']].reset_index(drop=True)
        test_ids = job['test_ids']
    else:
        train = clinical[clinical.dataset_id.eq(job['training_dataset'])].reset_index(drop=True)
        test_ids = clinical.loc[clinical.dataset_id.isin(job['external_datasets']), 'sample_id'].tolist()
    assert_partition(clinical, train.sample_id, test_ids, protect_groups=job['branch'] == 'lodo')
    stratified = job['branch'] == 'lodo'
    encoder = BaselineEncoder('penalized_cox', genes)
    provider = feature_provider(values, registry, job, encoder, out / 'features', genes)
    fits = out / 'fits'
    primary, bic = fits / 'cox', fits / 'cox_bic'
    ids = train.sample_id.tolist()
    a, b, outer_audit, temporary = provider.pair(ids, test_ids, 'outer')
    master = out / 'selection/master'
    outer = write_partition(out / 'work/outer', a['features'], b['features'], train, test_ids,
                            genes, stratified=stratified, master_directory=master)
    del a, b
    gc.collect()
    provider.cleanup(temporary)
    run_r('master', outer, master, unit_identity=identity, job=job)
    plans, scored = [], []
    for number, ti, vi in inner_plan(train, job):
        training, validation = train.iloc[ti], train.iloc[vi]
        tid, vid = training.sample_id.tolist(), validation.sample_id.tolist()
        plans.append({'inner_fold': number, 'train_ids': tid, 'validation_ids': vid,
            'validation_datasets': sorted(validation.dataset_id.unique()),
            'validation_groups': sorted(validation.lodo_group_id.unique())})
        a, b, audit, temporary = provider.pair(tid, vid, f'inner_{number}')
        part = write_partition(out / 'work' / f'inner_{number}', a['features'], b['features'],
            training, vid, genes, stratified=stratified, validation_labels=validation, inner_fold=number)
        del a, b
        gc.collect()
        destination = out / 'selection' / f'inner_{number}'
        run_r('inner', part, destination, master / 'lambda_grid.json', unit_identity=identity, job=job)
        atomic_json(destination / 'input_audit.json', audit)
        score = pd.read_csv(destination / 'validation_scores.csv')
        if not np.isfinite(score.deviance).all():
            raise RuntimeError('Nonfinite inner deviance')
        scored.append(score)
        retire_matrices(part)
        provider.cleanup(temporary)
    scores = pd.concat(scored, ignore_index=True)
    grid = read_json(master / 'lambda_grid.json')['lambda_axis']
    grid = grid if isinstance(grid, list) else [grid]
    grouped = scores.groupby('grid_index', sort=True).deviance.agg(['mean', 'size'])
    if grouped.index.tolist() != list(range(len(grid))) or grouped['size'].nunique() != 1:
        raise RuntimeError('Incomplete common-grid inner validation')
    if scores.duplicated(['inner_fold', 'dataset_id', 'grid_index']).any():
        raise RuntimeError('Duplicate inner score')
    selected_index = int(grouped['mean'].idxmin())  # path is decreasing; ties select stronger penalty
    selection = {'rule': 'minimum_equal_cohort_inner_deviance', 'grid_index': selected_index,
        'mean_inner_deviance': float(grouped.loc[selected_index, 'mean']), 'validation_components': int(grouped.loc[selected_index, 'size']),
        'lambda_axis': grid[selected_index], 'tie_break': 'largest_penalty',
        'candidate_grid_origin': 'full_outer_training_master_path_no_outer_test_outcomes'}
    selection_path = out / 'selection/selected.json'
    atomic_json(selection_path, selection)
    atomic_json(out / 'selection/inner_fold_plan.json', plans)
    scores.to_csv(out / 'selection/all_inner_scores.csv', index=False)
    grouped.to_csv(out / 'selection/mean_inner_deviance.csv')
    run_r('final', outer, primary, selection_path, unit_identity=identity, job=job)
    run_r('bic', outer, bic, unit_identity=identity, job=job)
    for head, directory in [('cox', primary), ('cox_bic', bic)]:
        pred = pd.read_csv(directory / 'predictions.csv', dtype={'sample_id': str})
        if pred.sample_id.tolist() != test_ids or not np.isfinite(pred.risk).all():
            raise RuntimeError('Final prediction population/order differs')
        audit = read_json(directory / 'training_audit.json')
        convergence = read_json(directory / 'convergence.json')
        chosen = read_json(directory / 'selection.json')
        if (convergence.get('strict_refit_strategy') != 'descending_lambda_prefix'
                or convergence.get('strict_refit_path_points') != chosen['grid_index'] + 1):
            raise RuntimeError('Selected model was not verified along the exact penalty prefix')
        metadata = {'job': job, 'head': head, 'fold': 0, 'train_ids': ids, 'test_ids': test_ids,
            'selected': chosen, 'inner_fold_plan': plans if head == 'cox' else [],
            'inner_cv': head == 'cox', 'n_training': len(train), 'training_events': int(train.event.sum()),
            'input_audit': outer_audit, 'head_sha256': sha256(directory / 'head.rds'),
            'frozen_encoder': False, 'raw_expression_no_encoder': True,
            'loss_id': 'glmnet_Breslow_unit_weight_BIC_alpha05' if head == 'cox_bic' else 'glmnet_Breslow_equal_dataset_event_mean_alpha001',
            'prediction_replay': True, 'test_outcomes_used_for_fitting': False,
            'feature_gene_order': genes, 'software_versions': audit['software'], 'convergence': convergence,
            'raw_L2_used': False, 'historical_tcga_refits': 0,
            'numerical_recovery': {'configured_mxitnr': read_json(ROOT / 'config/glmnet.json')['mxitnr'],
                'path_mxitnr': audit['mxitnr'],
                'selected_verification_mxitnr': convergence.get('strict_refit_controls', {}).get('mxitnr', audit['mxitnr']),
                'solver_centering': audit['solver_centering'],
                'solver_time': audit['solver_time'],
                'raw_result_policy': ('tcga_external_units_with_uniform_time_safe_solver' if transfer else
                                      'fresh_41_non_tcga_units_with_uniform_time_safe_solver'),
                'statistical_settings_changed': False},
            'imported_r_stages': [str(p.relative_to(out)) for p in out.rglob('import_receipt.json')]}
        atomic_json(directory / 'fit_meta.json', metadata)
        complete(directory, digest({'unit': identity, 'head': head, 'train': ids, 'test': test_ids}),
                 sorted(p for p in directory.rglob('*') if p.is_file() and p != directory / 'complete.json'))
    retire_matrices(outer)
    provider.finish()
    selection_artifacts = sorted(p for p in (out / 'selection').rglob('*') if p.is_file())
    complete(out, identity, [primary / 'complete.json', bic / 'complete.json', *selection_artifacts],
             job=job, head_fits=2, primary='raw_glmnet_cox_alpha001', additional='raw_glmnet_cox_bic_alpha05')
    print(f'Completed {job["job_id"]}: lambda.min and historical-setting BIC, {len(test_ids)} patients each', flush=True)


if __name__ == '__main__':
    main()
