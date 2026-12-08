#!/usr/bin/env python3
"""Collect authenticated fits and evaluate their saved predictions."""
from pathlib import Path
import argparse
import subprocess
import sys
import json
from functools import lru_cache
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.core import (ROOT, DATA, PACKAGE, TCGA_PREPARED, config, read_json, require_slurm,
    atomic_json, record, verify_cpu_gate, historical_cox_root, authenticate_historical_cox, verify_input, sha256,
    tcga_input_directory)
from common.execution import verify_source, origin_receipt
from common.datasets import labels
from common.datasets import inventory
from common.skcm_design import DESIGN as SKCM_DESIGN


@lru_cache(maxsize=128)
def native_panel_status(task, cohort):
    path = DATA / task / cohort / 'native/preprocessing.json'
    return bool(read_json(path).get('source_panel_restricted', False)) if path.exists() else False


def annotate(predictions, truth, job, head, route=None):
    if predictions.sample_id.duplicated().any():
        raise ValueError('Duplicate patient predictions in a fit')
    joined = predictions.merge(truth, on='sample_id', how='left', validate='one_to_one', suffixes=('', '_label'))
    if len(joined) != len(predictions) or joined.event.isna().any() or not np.isfinite(joined.risk).all():
        raise ValueError('Predictions do not match canonical outcomes')
    joined['task'], joined['branch'] = job['task'], job['branch']
    joined['cohort'] = joined.dataset_id
    joined['family'], joined['state'], joined['head'] = job['family'], job['state'], head
    joined['model'] = f'm1000_{job["state"]}_{head}' if job['family'] == 'm1000' else {'penalized_cox': ('raw_glmnet_cox_bic_alpha05' if head == 'cox_bic' else 'raw_glmnet_cox_alpha001'), 'bulkrnabert': 'bulkrnabert_mlp_cox', 'bulkformer': 'bulkformer_mean_cox'}[job['family']]
    joined['route'], joined['correction'] = route or job['route'], job['correction']
    joined['source_set'], joined['loss_id'] = 'new_survival_complete', 'breslow_event_mean_v1'
    if job['family'] == 'penalized_cox':
        joined['source_set'] = 'new_glmnet_raw'
        joined['loss_id'] = 'glmnet_Breslow_unit_weight_BIC_alpha05' if head == 'cox_bic' else 'glmnet_Breslow_equal_dataset_event_mean_alpha001'
    if config().get('design') == SKCM_DESIGN:
        joined['source_set'] = 'expanded_SKCM_PFS_refit'
        if job['family'] == 'penalized_cox':
            bic = head == 'cox_bic'
            joined['model'] = 'skcm_glmnet_cox_bic_alpha05' if bic else 'skcm_glmnet_cox_alpha001'
            joined['route'] = 'log2_expression' if bic else 'linear_TPM'
            joined['loss_id'] = 'glmnet_Breslow_BIC_alpha05' if bic else 'glmnet_Breslow_grouped_CV_alpha001'
    joined['bridge_expression_transductive'] = joined.route.eq('pseudo_tpm')
    joined['combat_expression_transductive'] = joined.correction.eq('combat_transductive')
    joined['source_panel_restricted'] = (job['family'] != 'm1000' and
        any(native_panel_status(job['task'], d['dataset_id']) for d in inventory(job['task'])))
    return joined


def check_fit_population(pred, meta, job, head, fold, truth, source):
    if job['branch'] == 'lodo':
        expected = set(job['test_ids'])
    elif job['branch'] == 'external':
        expected = set(truth.loc[truth.dataset_id.isin(job['external_datasets']), 'sample_id'])
        training = truth.loc[truth.dataset_id.eq(job['training_dataset'])]
        if (meta['train_ids'] != training.sample_id.tolist()
                or meta['n_training'] != len(training)
                or meta['training_events'] != int(training.event.sum())):
            raise RuntimeError(f'Wrong TCGA training population: {job["job_id"]}/{head}')
    else:
        assignments = pd.read_csv(verify_input(tcga_input_directory(job['cancer']) / 'fold_assignments.csv'), dtype={'patient_id': str})
        patients = assignments.loc[assignments.fold.eq(fold) & assignments.split.eq('test'), 'patient_id']
        expected = set(truth.set_index('patient_id').loc[patients, 'sample_id'])
        if config().get('design') == SKCM_DESIGN:
            train = assignments.loc[assignments.fold.eq(fold) & assignments.split.eq('train'), 'patient_id'].tolist()
            training_events = int(truth.set_index('patient_id').loc[train, 'event'].sum())
            if (meta['train_ids'] != train or meta['n_training'] != len(train)
                    or meta['training_events'] != training_events):
                raise RuntimeError(f'Wrong SKCM training population: {job["job_id"]}/{head}/{fold}')
    if pred.sample_id.duplicated().any() or set(pred.sample_id) != expected or set(meta['test_ids']) != expected:
        raise RuntimeError(f'Wrong held-out patient set: {job["job_id"]}/{head}/{fold}')
    if not pred.fold.eq(fold).all() or meta['fold'] != fold or meta['head'] != head or meta['job'] != job:
        raise RuntimeError('Fit/prediction identity differs from the locked head and fold')
    if set(meta['train_ids']) & expected or meta['test_outcomes_used_for_fitting'] or not meta['prediction_replay']:
        raise RuntimeError('Fit overlap, outcome-use or prediction-replay audit failed')


def check_transfer_fit(meta, job, head, correction):
    audit = meta['input_audit']
    if (audit.get('correction') != job['correction'] or audit.get('route') != job['route']
            or audit.get('outcomes_used') is not False or audit.get('bridge_uses_evaluation_expression')):
        raise RuntimeError(f'Invalid transfer input audit: {job["job_id"]}/{head}')
    if audit.get('shared_combat_receipt') != correction:
        raise RuntimeError(f'Transfer fit used a different pooled correction: {job["job_id"]}/{head}')
    if correction is not None and (audit.get('combat_status') != 'corrected'
                                   or audit.get('heldout_expression_used') is not True):
        raise RuntimeError(f'Pooled ComBat audit incomplete: {job["job_id"]}/{head}')
    if job['family'] == 'penalized_cox':
        convergence = meta['convergence']
        if (convergence.get('strict_refit_strategy') != 'descending_lambda_prefix'
                or convergence.get('strict_refit_path_points') != meta['selected']['grid_index'] + 1
                or meta.get('raw_L2_used') is not False):
            raise RuntimeError(f'Transfer glmnet convergence audit failed: {job["job_id"]}/{head}')


def historical_predictions(bic=False):
    archive = historical_cox_root(bic)
    base = archive / 'historical' / ('glmnet_cox_results_en_BIC' if bic else 'glmnet_cox_results')
    source_script = archive / 'historical/execution_records' / ('penalizedCox_TCGA_en_BIC.R' if bic else 'penalizedCox_TCGA.R')
    script_hash = sha256(verify_input(source_script))
    frames = []
    for cancer in config()['cancers']:
        pred = pd.read_csv(verify_input(base / f'{cancer}_glmnet_cox_predictions.csv'), dtype={'patient_id': str})
        canonical = pd.read_csv(verify_input(TCGA_PREPARED / cancer / 'labels.csv'), dtype={'patient_id': str, 'sample_id': str})
        assignments = pd.read_csv(verify_input(TCGA_PREPARED / cancer / 'fold_assignments.csv'), dtype={'patient_id': str})
        expected = assignments[assignments.split.eq('test')].set_index('patient_id').fold
        if pred.patient_id.duplicated().any() or set(pred.patient_id) != set(canonical.patient_id):
            raise ValueError(f'Historical Cox patient mismatch: {cancer}')
        np.testing.assert_array_equal(pred.fold, expected.loc[pred.patient_id])
        truth = canonical.set_index('patient_id').loc[pred.patient_id]
        np.testing.assert_array_equal(pred.event, truth.event)
        differing = pred.time.to_numpy() != truth.time.to_numpy()
        if not np.all((pred.time.to_numpy()[differing] == .01) & (truth.time.to_numpy()[differing] == 0)):
            raise ValueError('Unexpected historical outcome-time discrepancy')
        frame = truth.reset_index().copy()
        frame['risk'], frame['fold'] = pred.risk.to_numpy(), pred.fold.to_numpy()
        frame['task'], frame['branch'], frame['cohort'] = 'tcga', 'tcga', 'TCGA_' + cancer
        frame['family'], frame['state'], frame['head'] = 'penalized_cox', 'historical', 'elastic_net_cox'
        frame['model'] = 'historical_glmnet_cox_bic_alpha05' if bic else 'historical_glmnet_cox_alpha001'
        frame['route'], frame['correction'] = ('historical_log2_expression' if bic else 'historical_raw_expression'), 'none'
        frame['source_set'], frame['loss_id'] = ('historical_Jubels_BIC' if bic else 'historical_Jubels_main'), 'historical_glmnet_cox'
        frame['bridge_expression_transductive'], frame['combat_expression_transductive'] = False, False
        frame['source_panel_restricted'] = False
        frame['source_run'] = 'historical_bic_import' if bic else 'historical_main_import'
        frame['source_code_identity'] = script_hash
        frame['source_job_id'] = ('historical_bic_' if bic else 'historical_') + cancer
        frame['source_job_identity'] = 'historical_bic_import' if bic else 'historical_main_import'
        frame['source_completion_sha256'] = sha256(base / f'{cancer}_glmnet_cox_predictions.csv')
        frame['input_correction'] = 'historical_bic_metric_direction_corrected' if bic else 'unchanged_historical_main'
        frame['head_sha256'] = 'historical_weights_not_archived'
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    require_slurm()
    verify_cpu_gate()
    transfer = config().get('design') == 'tcga-external'
    skcm = config().get('design') == SKCM_DESIGN
    verify_command = [config()['python'], '-B', str(ROOT / 'scripts/verify_release.py')]
    if transfer and (ROOT / 'provenance/verified_collection.json').exists():
        subprocess.run(verify_command, check=True)
        return
    if skcm and (ROOT / 'provenance/verified_collection.json').exists():
        from collect_skcm import publish
        publish()
        return
    if not (transfer or skcm):
        authenticate_historical_cox()
    frames, coverage = [], []
    origins = []
    truth_cache = {}
    for job in read_json(ROOT / 'config/jobs.json'):
        source, out = verify_source(job)
        origin = origin_receipt(job, source, out)
        if skcm:
            origin['input_correction'] = 'historical_melanoma_expression_PFS_eligibility'
        correction = None
        if transfer:
            from common.shared_combat import verify_job

            marker = verify_job(job)
            correction = record(marker) if marker is not None else None
        origins.append(origin)
        if job['branch'] == 'tcga':
            truth = pd.read_csv(verify_input(tcga_input_directory(job['cancer']) / 'labels.csv'), dtype={'sample_id': str})
        else:
            if job['task'] not in truth_cache:
                truth_cache[job['task']] = labels(job['task'])
            truth = truth_cache[job['task']]
        for fold in (range(1, 6) if job['branch'] == 'tcga' else [0]):
            root = out / 'fits' / f'fold_{fold}' if fold else out / 'fits'
            for head in job['heads']:
                path = root / head
                pred = pd.read_csv(path / 'predictions.csv', dtype={'sample_id': str},
                                   float_precision='round_trip' if transfer or skcm else None)
                meta = read_json(path / 'fit_meta.json')
                check_fit_population(pred, meta, job, head, fold, truth, source)
                if transfer:
                    check_transfer_fit(meta, job, head, correction)
                frames.append(annotate(pred, truth, job, head).assign(**origin, head_sha256=meta['head_sha256']))
                coverage.append({'task': job['task'], 'branch': job['branch'], 'family': job['family'],
                    'state': job['state'], 'head': head, 'fold': fold, 'job_id': job['job_id'],
                    'fit_directory': str(path.relative_to(PACKAGE)), 'head_sha256': meta['head_sha256'], **origin,
                    'training_n': meta['n_training'], 'training_events': meta['training_events'],
                    'rank': meta['selected'].get('rank'), 'test_n': len(pred), 'new_fit': True})
        if job['branch'] == 'external' and job['family'] == 'm1000':
            for head in job['heads']:
                path = out / 'scores/pseudo_tpm' / head / 'predictions.csv'
                if path.exists():
                    if transfer:
                        raise RuntimeError('Unexpected pseudo-TPM artifact in direct TCGA transfer')
                    meta = read_json(out / 'fits' / head / 'fit_meta.json')
                    scored = pd.read_csv(path, dtype={'sample_id': str})
                    score_meta = read_json(path.parent / 'score_meta.json')
                    if set(scored.sample_id) != set(score_meta['test_ids']) or score_meta['new_fit_performed'] or score_meta['target_outcomes_used']:
                        raise RuntimeError('Invalid frozen-head external scoring population/provenance')
                    frames.append(annotate(scored, truth, job, head, 'pseudo_tpm').assign(**origin, head_sha256=meta['head_sha256']))
    if not (transfer or skcm):
        frames.extend([historical_predictions(), historical_predictions(bic=True)])
    predictions = pd.concat(frames, ignore_index=True)
    fields = ['task', 'branch', 'cohort', 'endpoint', 'time_unit', 'sample_id', 'patient_id', 'time', 'event',
        'risk', 'fold', 'family', 'model', 'state', 'head', 'route', 'correction', 'source_set', 'loss_id',
        'bridge_expression_transductive', 'combat_expression_transductive', 'source_panel_restricted',
        'source_run', 'source_code_identity', 'source_job_id', 'source_job_identity',
        'source_completion_sha256', 'input_correction', 'head_sha256']
    keys = ['task', 'cohort', 'model', 'route', 'correction', 'sample_id']
    if predictions.duplicated(keys).any():
        raise RuntimeError('Duplicate final patient/model/route/correction prediction')
    output = ROOT / 'reports'
    predictions[fields].to_csv(output / 'predictions.csv.gz', index=False)
    pd.DataFrame(coverage).to_csv(output / 'fit_coverage.csv', index=False)
    collection = {'jobs': origins, 'historical_cox_folds_reused': 0 if transfer or skcm else 250,
                  'historical_cox_refits': 10 if skcm else 0, 'bic_included': True}
    if transfer:
        collection['design'] = 'tcga-external'
    elif skcm:
        collection['design'] = SKCM_DESIGN
    else:
        collection.update(historical_main_cox_root=str(historical_cox_root()),
                          historical_bic_cox_root=str(historical_cox_root(True)))
    atomic_json(ROOT / 'provenance/collection_origins.json', collection)
    for task, frame in predictions.groupby('task', sort=False):
        frame[fields].to_csv(ROOT / task / 'results/predictions.csv.gz', index=False)
    subprocess.run([config()['rscript'], str(ROOT / 'scripts/evaluate.R'), str(ROOT)], check=True)
    if skcm:
        from collect_skcm import verify_and_publish
        verify_and_publish()
        return
    subprocess.run([config()['python'], '-B', str(ROOT / 'scripts/plot.py')], check=True)
    if not transfer:
        subprocess.run([config()['python'], '-B', str(ROOT / 'scripts/build_browse.py'),
                        '--run-root', str(ROOT), '--package-root', str(PACKAGE)], check=True)
    subprocess.run(verify_command, check=True)


if __name__ == '__main__':
    main()
