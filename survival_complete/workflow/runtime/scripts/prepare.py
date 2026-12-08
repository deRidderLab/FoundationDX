#!/usr/bin/env python3
"""Authenticate an isolated reproduction and run its CPU numerical smoke once."""
from pathlib import Path
import argparse
import ast
import importlib.util
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import core
from common.datasets import inventory, labels
from common.splits import assert_partition, inner_plan
from common.resources import gpu_profiles
from common import transfer_design
from common import skcm_design


def write_once(path, value):
    if path.exists():
        if core.read_json(path) != value:
            raise RuntimeError('Existing preparation receipt differs: ' + str(path))
    else:
        core.atomic_json(path, value)


def validate_numerical_contract():
    contract = core.read_json(core.ROOT / 'config/numerical_contract.json')
    required = {'scripts/glmnet_helpers.R', 'scripts/glmnet_partition.R',
                'scripts/run_sva_combat.R', 'config/glmnet.json'}
    if contract.get('status') != 'passed' or not required <= set(contract.get('scientific_files', {})):
        raise RuntimeError('Incomplete accepted numerical contract')
    for name, expected in contract['scientific_files'].items():
        path = core.local(core.ROOT / name)
        path.relative_to(core.ROOT)
        if core.sha256(path) != expected:
            raise RuntimeError('Accepted scientific implementation changed: ' + name)
    records = contract.get('files', [])
    if not records:
        raise RuntimeError('Numerical contract has no saved proof')
    diagnostics = []
    for item in records:
        path = core.check_record(item)
        if path.name == 'diagnostic_result.json':
            result = core.read_json(path)
            if (result.get('status') != 'passed' or result.get('training_only') is not True
                    or result.get('statistical_settings_changed') is not False
                    or result.get('strict_refit_strategy') != 'descending_lambda_prefix'):
                raise RuntimeError('Saved real-data numerical evidence did not pass')
            diagnostics.append(item)
    if not diagnostics:
        raise RuntimeError('Missing accepted real-data diagnostic result')
    cfg = core.read_json(core.ROOT / 'config/glmnet.json')
    expected = {'alpha': .01, 'mxitnr': 10000, 'maxit': 1000000,
                'thresh': 1e-12, 'verification_thresh': 1e-14,
                'epsnr': 1e-10, 'verification_epsnr': 1e-12,
                'kkt_relative_tolerance': 1e-5,
                'prediction_stability_atol': 1e-5, 'prediction_stability_rtol': 1e-5,
                'solver_centering': 'within_risk_stratum_preserve_original_weighted_scale',
                'solver_time_coordinate': 'ordered_unique_rank_fraction'}
    if any(cfg.get(k) != v for k, v in expected.items()) or cfg['bic']['alpha'] != .5:
        raise RuntimeError('Accepted numerical controls differ')
    return {'status': 'passed', 'code_identity': core.code_identity(),
            'strict_refit_strategy': 'descending_lambda_prefix',
            'accepted_evidence_imported': True, 'real_data_fits_rerun': False,
            'scientific_files': contract['scientific_files'], 'proof_files': records,
            'statistical_settings_changed': False}


def validate_transfer(jobs, populations):
    contract = core.read_json(core.ROOT / 'config/tcga_external.json')
    if jobs != transfer_design.jobs_for(contract):
        raise RuntimeError('TCGA external job schedule differs from its locked design')
    release = core.local(core.SHARED / 'provenance/release.json')
    if core.sha256(release) != contract['base_release_sha256']:
        raise RuntimeError('Matched no-ComBat benchmark release differs from the approved source')
    predicted_rows = 0
    for study in contract['tasks']:
        task = study['task']
        table = populations[task]
        if table.patient_id.duplicated().any():
            raise RuntimeError('Duplicate patient in the TCGA transfer population: ' + task)
        train = table[table.dataset_id.eq(study['training_dataset'])]
        test = table[table.dataset_id.isin(study['external_datasets'])]
        if (set(test.dataset_id) != set(study['external_datasets'])
                or (len(train), int(train.event.sum()), len(test), int(test.event.sum()))
                != (study['training_samples'], study['training_events'], study['external_samples'], study['external_events'])):
            raise RuntimeError('TCGA transfer population differs from its locked design: ' + task)
        train_ids, test_ids = train.sample_id.tolist(), test.sample_id.tolist()
        assert_partition(table, train_ids, test_ids)
        if task in {'breast', 'colon'}:
            split = core.read_json(core.verify_input(core.SHARED / task / 'splits/external.json'))
            if (split['train_ids'] != train_ids or split['test_ids'] != test_ids
                    or split['external_datasets'] != study['external_datasets']):
                raise RuntimeError('Transferred split differs from the original no-ComBat arm: ' + task)
        predicted_rows += len(test) * sum(len(job['heads']) for job in jobs if job['task'] == task)
    if predicted_rows != 87280:
        raise RuntimeError('Expected 87280 TCGA transfer predictions')
    return predicted_rows


def validate_inputs_and_design(jobs):
    settings = core.config()
    transfer = settings.get('design') == transfer_design.DESIGN
    n_jobs, n_heads, n_raw, n_cells = (30, 60, 6, 320) if transfer else (383, 1644, 41, 1054)
    if len(jobs) != n_jobs or len({j['job_id'] for j in jobs}) != n_jobs or core.expected_fits() != n_heads:
        raise RuntimeError(f'The locked {n_jobs}-unit / {n_heads}-head design changed')
    raw = [i for i, j in enumerate(jobs) if j['family'] == 'penalized_cox']
    if len(raw) != n_raw or any(jobs[i]['heads'] != ['cox', 'cox_bic'] or jobs[i]['branch'] == 'tcga' for i in raw):
        raise RuntimeError(f'Raw design must contain exactly {n_raw} non-TCGA dual-head units')
    if settings['raw_concurrency'] != 20 or settings['raw_pilot_indices'] != ([] if transfer else [12, 159, 375, 380]):
        raise RuntimeError('CPU pilot/concurrency policy differs')
    profiles = gpu_profiles()
    if [profiles[p]['max_concurrent_jobs'] for p in ('small', 'large')] != [8, 3]:
        raise RuntimeError('GPU concurrency policy differs')
    populations = {}
    for task in ('breast', 'colon', 'soft_tissue_sarcoma', 'melanoma'):
        truth = labels(task)
        if truth.sample_id.duplicated().any():
            raise RuntimeError('Duplicate clinical sample: ' + task)
        populations[task] = truth
        for item in inventory(task):
            expected = truth.loc[truth.dataset_id.eq(item['dataset_id']), 'sample_id'].tolist()
            for family in ('m1000', 'penalized_cox'):
                base = core.cohort_input_directory(task, item['dataset_id'], family)
                registry = pd.read_csv(core.verify_input(base / 'samples.csv'), dtype={'sample_id': str})
                genes = core.read_json(core.verify_input(base / 'genes.json'))
                matrix = np.load(core.verify_input(base / 'expression.npy'), mmap_mode='r')
                if registry.sample_id.tolist() != expected or matrix.shape != (len(expected), len(genes)) or len(set(genes)) != len(genes):
                    raise RuntimeError('Expression/clinical/schema mismatch: ' + str(base))
    corrected = core.cohort_input_directory('soft_tissue_sarcoma', 'TCGA_SARC', 'm1000')
    audit = core.read_json(core.verify_input(corrected / 'preprocessing.json'))
    if (audit.get('source') != 'canonical_TCGA_SARC_native_matrix_reindexed_to_M1000_panel'
            or audit.get('native_affine_applied') is not False
            or audit.get('outcomes_used_for_expression_transformation') is not False):
        raise RuntimeError('Corrected SARC coordinate is not authenticated')
    for item in audit['source_records']:
        core.verify_input(core.PACKAGE / item['path'])
        core.check_record(item)
    verified_partitions = set()
    for j in jobs:
        if j['branch'] == 'tcga':
            continue
        truth = populations[j['task']]
        if j['branch'] == 'lodo':
            train, test = j['train_ids'], j['test_ids']
        else:
            train = truth.loc[truth.dataset_id.eq(j['training_dataset']), 'sample_id'].tolist()
            test = truth.loc[truth.dataset_id.isin(j['external_datasets']), 'sample_id'].tolist()
        partition = (j['task'], j['branch'], tuple(train), tuple(test))
        if partition in verified_partitions:
            continue
        assert_partition(truth, train, test, protect_groups=j['branch'] == 'lodo')
        # All model families and routes sharing this ordered partition use the same inner folds.
        inner_plan(truth.set_index('sample_id', drop=False).loc[train].reset_index(drop=True), j)
        verified_partitions.add(partition)
    cancers = settings['cancers']
    n_cancers = 0 if transfer else 25
    if len(cancers) != n_cancers or len(set(cancers)) != n_cancers:
        raise RuntimeError(f'Unexpected TCGA PFS cancer coverage for this design: {cancers}')
    for cancer in cancers:
        base = core.TCGA_PREPARED / cancer
        truth = pd.read_csv(core.verify_input(base / 'labels.csv'), dtype={'sample_id': str, 'patient_id': str})
        folds = pd.read_csv(core.verify_input(base / 'fold_assignments.csv'), dtype={'patient_id': str})
        held = []
        for fold in range(1, 6):
            group = folds[folds.fold.eq(fold)]
            train = group.loc[group.split.eq('train'), 'patient_id'].tolist()
            test = group.loc[group.split.eq('test'), 'patient_id'].tolist()
            assert_partition(truth, train, test)
            held.extend(test)
        if sorted(held) != sorted(truth.sample_id):
            raise RuntimeError('TCGA held-out coverage differs: ' + cancer)
    spec = importlib.util.spec_from_file_location('runtime_release_check', core.ROOT / 'scripts/verify_release.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if len(module.expected_cells(jobs)) != n_cells:
        raise RuntimeError(f'Expected {n_cells} final metric cells')
    counts = {'jobs': n_jobs, 'array_units': n_jobs, 'new_heads': n_heads, 'new_final_heads': n_heads,
              'metric_cells': n_cells, 'expected_final_metric_cells': n_cells,
              'raw_units': n_raw, 'raw_heads': 2 * n_raw, 'historical_cox_folds_reused': 0 if transfer else 250,
              'historical_tcga_refits': 0, 'corrected_sarc_input': str(corrected.relative_to(core.PACKAGE))}
    if transfer:
        counts['prediction_rows'] = validate_transfer(jobs, populations)
    return counts


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    core.require_slurm()
    core.verify_launch_seal()
    if core.config().get('design') == skcm_design.DESIGN:
        from prepare_skcm import prepare
        prepare()
        return
    transfer = core.config().get('design') == transfer_design.DESIGN
    for folder in ('logs', 'reports', 'provenance', 'cache'):
        (core.ROOT / folder).mkdir(parents=True, exist_ok=True)
    for task in core.config()['tasks']:
        for folder in ('outputs', 'results', 'plots'):
            (core.ROOT / task / folder).mkdir(parents=True, exist_ok=True)
    for item in core.input_inventory().values():
        core.verify_input(core.PACKAGE / item['path'])
    numerical = validate_numerical_contract()
    if (core.ROOT / 'provenance/cpu_gate.json').exists():
        core.verify_cpu_gate()
        if core.read_json(core.ROOT / 'provenance/numerical_validation.json') != numerical:
            raise RuntimeError('Prior numerical receipt differs')
        if transfer:
            from common import shared_combat
            for index in range(len(transfer_design.combat_slots())):
                if shared_combat.completion_path(index).exists():
                    shared_combat.verify_index(index)
        # Completed/partial units retain their original receipt identities.
        for job in core.read_json(core.ROOT / 'config/jobs.json'):
            output = core.output_directory(job)
            if (output / 'complete.json').is_file():
                core.is_complete(output, core.job_identity(job))
        print('Reused authenticated preparation and CPU gate without rewriting receipts', flush=True)
        return
    jobs = core.read_json(core.ROOT / 'config/jobs.json')
    counts = validate_inputs_and_design(jobs)
    for p in core.ROOT.rglob('*.py'):
        if any(part in ('cache', 'outputs') for part in p.relative_to(core.ROOT).parts):
            continue
        ast.parse(p.read_text(), filename=str(p))
    write_once(core.ROOT / 'provenance/numerical_validation.json', numerical)
    write_once(core.ROOT / 'provenance/staging.json', {'status': 'passed', 'code_identity': core.code_identity(),
        'files': list(core.input_inventory().values())})
    write_once(core.ROOT / 'provenance/prepared.json', {'status': 'passed', 'code_identity': core.code_identity(),
        'files': [core.record(core.ROOT / 'config/input_records.json')], 'counts': counts,
        'fresh_run': True, 'cross_run_stage_reuse': False})
    encoder_source = core.ROOT / 'config/encoders.json'
    encoder_target = core.ROOT / 'provenance/encoders.json'
    if encoder_target.exists():
        if core.sha256(encoder_target) != core.sha256(encoder_source):
            raise RuntimeError('Existing encoder receipt changed')
    else:
        shutil.copyfile(encoder_source, encoder_target)
    if not transfer:
        core.authenticate_historical_cox()
    write_once(core.ROOT / 'reports/expected_counts.json', counts)
    env = {**os.environ, 'M1000_COMPLETE_ROOT': str(core.ROOT), 'PYTHONDONTWRITEBYTECODE': '1'}
    commands = [[sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(core.ROOT / 'tests'), '-p', 'test_*.py']]
    commands += [[core.config()['rscript'], str(core.ROOT / 'tests' / name)] for name in (
        'reviewer_production_glmnet.R', 'reviewer_solver_centering.R',
        'reviewer_solver_time.R', 'reviewer_strict_warm_path.R')]
    commands += [[sys.executable, '-B', str(core.ROOT / 'tests/production_pipeline_smoke.py')]]
    for i, command in enumerate(commands):
        with (core.ROOT / 'logs' / f'prepare_test_{i}.out').open('w') as stdout, (core.ROOT / 'logs' / f'prepare_test_{i}.err').open('w') as stderr:
            subprocess.run(command, check=True, cwd=core.ROOT, env=env, stdout=stdout, stderr=stderr)
    proof = ['provenance/prepared.json', 'provenance/staging.json', 'provenance/encoders.json',
             'config/input_records.json', 'config/numerical_contract.json',
             'provenance/numerical_validation.json', 'reports/production_pipeline_smoke.json']
    core.atomic_json(core.ROOT / 'provenance/cpu_gate.json', {'status': 'passed',
        'code_identity': core.code_identity(), 'files': [core.record(core.ROOT / p) for p in proof],
        'strict_refit_strategy': 'descending_lambda_prefix', 'counts': counts,
        'preparation_job_id': os.environ['SLURM_JOB_ID'], 'historical_refits': 0, 'gpu_used': False})
    core.verify_cpu_gate()
    print(f"Prepared {counts['array_units']} units / {counts['new_final_heads']} new heads / "
          f"{counts['historical_cox_folds_reused']} imported historical folds", flush=True)


if __name__ == '__main__':
    main()
