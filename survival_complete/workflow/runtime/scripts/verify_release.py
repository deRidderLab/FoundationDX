#!/usr/bin/env python3
"""Verify the complete survival release and publish TCGA transfer results."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.core import (ROOT, DATA, PACKAGE, config, read_json, require_slurm, expected_fits,
    atomic_json, record, code_identity, check_record, verify_cpu_gate, historical_cox_root,
    authenticate_historical_cox, verify_input, output_directory, sha256)
from common.datasets import labels
from common.execution import verify_source


CELL_KEYS = ['task', 'cohort', 'model', 'route', 'correction']


def model_name(job, head):
    if job['family'] == 'm1000':
        return f'm1000_{job["state"]}_{head}'
    return {'penalized_cox': 'raw_glmnet_cox_bic_alpha05' if head == 'cox_bic' else 'raw_glmnet_cox_alpha001',
            'bulkrnabert': 'bulkrnabert_mlp_cox', 'bulkformer': 'bulkformer_mean_cox'}[job['family']]


def expected_cells(jobs):
    transfer = config().get('design') == 'tcga-external'
    keys = set()
    for job in jobs:
        cohorts = ['TCGA_' + job['cancer']] if job['branch'] == 'tcga' else (
            job['heldout_datasets'] if job['branch'] == 'lodo' else job['external_datasets'])
        for head in job['heads']:
            for cohort in cohorts:
                keys.add((job['task'], cohort, model_name(job, head), job['route'], job['correction']))
                if not transfer and job['branch'] == 'external' and job['family'] == 'm1000':
                    registry = pd.read_csv(DATA / job['task'] / cohort / 'm1000/samples.csv')
                    if registry.microarray.nunique() != 1:
                        raise RuntimeError('Mixed platform coordinate in external cohort')
                    if bool(registry.microarray.iloc[0]):
                        keys.add((job['task'], cohort, model_name(job, head), 'pseudo_tpm', job['correction']))
    if not transfer:
        for cancer in config()['cancers']:
            keys.add(('tcga', 'TCGA_' + cancer, 'historical_glmnet_cox_alpha001', 'historical_raw_expression', 'none'))
            keys.add(('tcga', 'TCGA_' + cancer, 'historical_glmnet_cox_bic_alpha05', 'historical_log2_expression', 'none'))
    return keys


def verify_transfer_predictions(jobs, fits, metrics, expected, corrections):
    from collect import check_transfer_fit

    predictions = pd.read_csv(ROOT / 'reports/predictions.csv.gz',
                              dtype={'sample_id': str, 'patient_id': str}, float_precision='round_trip')
    if (len(predictions) != expected['prediction_rows'] or len(predictions) != 87280
            or not predictions.fold.eq(0).all() or not np.isfinite(predictions.risk).all()
            or predictions.duplicated(CELL_KEYS + ['sample_id']).any()
            or predictions.duplicated(CELL_KEYS + ['patient_id']).any()):
        raise RuntimeError('Transfer prediction count, risk, sample, or fold audit failed')
    observed = predictions.groupby(CELL_KEYS, sort=False).agg(
        n_patients=('sample_id', 'size'), n_events=('event', 'sum')).sort_index()
    declared = metrics.set_index(CELL_KEYS)[['n_patients', 'n_events']].sort_index()
    pd.testing.assert_frame_equal(observed, declared, check_dtype=False)

    training = {task: labels(task) for task in config()['tasks']}
    fits = fits.set_index(['job_id', 'head'])
    groups = predictions.groupby(['source_job_id', 'head'], sort=False)
    if set(groups.groups) != set(fits.index):
        raise RuntimeError('Transfer predictions differ from the verified head inventory')
    fold_plans = {}
    for job in jobs:
        truth = training[job['task']]
        held_out = truth.loc[truth.dataset_id.isin(job['external_datasets'])]
        fitted_on = truth.loc[truth.dataset_id.eq(job['training_dataset'])]
        fields = ['sample_id', 'patient_id', 'cohort', 'endpoint', 'time_unit', 'time', 'event']
        canonical = held_out.rename(columns={'dataset_id': 'cohort'})[fields].sort_values('sample_id').reset_index(drop=True)
        if (job['branch'] != 'external' or job['correction'] not in {'none', 'combat_transductive'}
                or job['scoring_routes'] != [job['route']]
                or set(held_out.patient_id) & set(fitted_on.patient_id)):
            raise RuntimeError(f'Invalid TCGA-only transfer design: {job["job_id"]}')
        completed = output_directory(job)
        marker_hash = sha256(completed / 'complete.json')
        for head in job['heads']:
            key = (job['job_id'], head)
            fit = fits.loc[key, :]
            directory = completed / 'fits' / head
            meta = read_json(directory / 'fit_meta.json')
            scored = groups.get_group(key).sort_values('sample_id')
            if (int(fit.training_n) != len(fitted_on) or int(fit.test_n) != len(held_out)
                    or meta['train_ids'] != fitted_on.sample_id.tolist()
                    or not meta['prediction_replay'] or meta['test_outcomes_used_for_fitting']
                    or not scored.model.eq(model_name(job, head)).all()
                    or not scored.correction.eq(job['correction']).all()
                    or not scored.route.eq(job['route']).all()
                    or not scored.task.eq(job['task']).all()
                    or meta['head_sha256'] != fit.head_sha256
                    or str(directory.relative_to(PACKAGE)) != fit.fit_directory
                    or fit.source_completion_sha256 != marker_hash
                    or not scored.head_sha256.eq(fit.head_sha256).all()
                    or not scored.source_completion_sha256.eq(fit.source_completion_sha256).all()):
                raise RuntimeError(f'Transfer prediction lineage differs: {job["job_id"]}/{head}')
            check_transfer_fit(meta, job, head, corrections.get(job['job_id']))
            if head != 'cox_bic':
                plan = meta['inner_fold_plan']
                training_ids = set(meta['train_ids'])
                validation_ids = []
                if [p['inner_fold'] for p in plan] != [1, 2, 3, 4, 5]:
                    raise RuntimeError(f'Transfer inner fold count differs: {job["job_id"]}/{head}')
                for fold in plan:
                    fit_ids, valid_ids = fold['train_ids'], fold['validation_ids']
                    if (len(fit_ids) + len(valid_ids) != len(training_ids) or set(fit_ids) & set(valid_ids)
                            or set(fit_ids) | set(valid_ids) != training_ids):
                        raise RuntimeError(f'Transfer inner fold membership differs: {job["job_id"]}/{head}')
                    validation_ids.extend(valid_ids)
                if (len(validation_ids) != len(training_ids) or set(validation_ids) != training_ids
                        or fold_plans.setdefault(job['task'], plan) != plan):
                    raise RuntimeError(f'Transfer inner folds differ across arms or methods: {job["job_id"]}/{head}')
            pd.testing.assert_frame_equal(scored[fields].reset_index(drop=True), canonical,
                                          check_dtype=False, check_exact=False, atol=1e-12, rtol=0)
            saved = pd.read_csv(directory / 'predictions.csv', dtype={'sample_id': str},
                                float_precision='round_trip').sort_values('sample_id')
            pd.testing.assert_frame_equal(scored[['sample_id', 'risk']].reset_index(drop=True),
                                          saved[['sample_id', 'risk']].reset_index(drop=True),
                                          check_dtype=False, check_exact=True)
    return predictions


def verify_historical_metrics(metrics):
    folds = pd.read_csv(ROOT / 'reports/tcga_cindex_by_fold.csv')
    standardization = pd.read_csv(ROOT / 'reports/tcga_fold_standardization.csv')
    for model, base, constant_count in [
        ('historical_glmnet_cox_alpha001', historical_cox_root() / 'corrected', 19),
        ('historical_glmnet_cox_bic_alpha05', historical_cox_root(True) / 'corrected', 2)]:
        historical = metrics[metrics.model.eq(model)].copy()
        historical['cancer'] = historical.cohort.str.removeprefix('TCGA_')
        reference = pd.read_csv(verify_input(base / 'cindex_by_cancer.csv')).set_index('cancer')
        if len(historical) != 25 or historical.cancer.duplicated().any():
            raise RuntimeError('Historical cancer coverage differs')
        np.testing.assert_allclose(historical.cindex, reference.loc[historical.cancer, 'mean_fold_c_index'], atol=1e-12, rtol=0)
        selected = folds[folds.model.eq(model)].copy()
        selected['cancer'] = selected.cohort.str.removeprefix('TCGA_')
        reference_folds = pd.read_csv(verify_input(base / 'cindex_by_fold.csv')).set_index(['cancer', 'fold'])
        if len(selected) != 125 or selected.duplicated(['cancer', 'fold']).any():
            raise RuntimeError('Historical fold coverage differs')
        np.testing.assert_allclose(selected.cindex, [reference_folds.loc[(r.cancer, r.fold), 'c_index'] for r in selected.itertuples()], atol=1e-12, rtol=0)
        if int(standardization.loc[standardization.model.eq(model), 'constant'].sum()) != constant_count:
            raise RuntimeError('Historical constant-score fold count changed')


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    require_slurm()
    verify_cpu_gate()
    transfer = config().get('design') == 'tcga-external'
    if not transfer:
        authenticate_historical_cox()
    jobs = read_json(ROOT / 'config/jobs.json')
    fit_files, correction_paths, correction_by_job = [], set(), {}
    for job in jobs:
        _, out = verify_source(job)
        if transfer:
            from common.shared_combat import verify_job

            fit_files.append(out / 'complete.json')
            marker = verify_job(job)
            if marker is not None:
                correction_paths.add(marker)
                correction_by_job[job['job_id']] = record(marker)
    fits = pd.read_csv(ROOT / 'reports/fit_coverage.csv')
    metrics = pd.read_csv(ROOT / 'reports/metrics.csv')
    expected = read_json(ROOT / 'reports/expected_counts.json')
    if (len(fits) != expected_fits() or len(fits) != (60 if transfer else 1644)
            or len(metrics) != expected['expected_final_metric_cells']
            or len(jobs) != (30 if transfer else 383)):
        raise RuntimeError('Incomplete final fit/metric counts')
    expected_heads = {(j['job_id'], h, f) for j in jobs for h in j['heads']
                      for f in (range(1, 6) if j['branch'] == 'tcga' else [0])}
    actual_heads = list(fits[['job_id', 'head', 'fold']].itertuples(index=False, name=None))
    if len(set(actual_heads)) != len(actual_heads) or set(actual_heads) != expected_heads:
        raise RuntimeError('Exact head/fold identities differ')
    origins = fits.groupby('source_run').size().to_dict()
    if origins != {ROOT.name: len(fits)}:
        raise RuntimeError('Origin head counts differ')
    actual_cells = list(metrics[CELL_KEYS].itertuples(index=False, name=None))
    expected_keys = expected_cells(jobs)
    if len(set(actual_cells)) != len(actual_cells) or set(actual_cells) != expected_keys:
        raise RuntimeError('Exact expected model/cohort/route/correction cells differ')
    if len(expected_keys) != (320 if transfer else 1054) or metrics.model.eq('raw_penalized_cox').any():
        raise RuntimeError('Retired L2 included or expected design count changed')
    if not np.isfinite(metrics.cindex).all() or np.isinf(metrics.estimate).any():
        raise RuntimeError('Nonfinite concordance or infinite AUC')
    missing_auc = metrics.estimate.isna()
    if not metrics.loc[missing_auc, 'status'].str.startswith('not_estimable').all():
        raise RuntimeError('Missing AUC without an explicit non-estimability status')
    for metric in ('cindex', 'estimate'):
        finite = metrics.loc[np.isfinite(metrics[metric]), metric]
        if not finite.between(0, 1).all():
            raise RuntimeError('Survival discrimination outside [0,1]')
    if transfer:
        predictions = verify_transfer_predictions(jobs, fits, metrics, expected, correction_by_job)
        if len(correction_paths) != 8:
            raise RuntimeError('Expected eight authenticated pooled ComBat corrections')
    else:
        verify_historical_metrics(metrics)
    for task in metrics.task.unique():
        if not list((ROOT / task / 'plots').glob('*.png')):
            raise RuntimeError('Missing task plots: ' + task)
    artifacts = [record(p) for p in (ROOT / 'reports').glob('*') if p.is_file()]
    artifacts += [record(ROOT / 'index.html'), record(ROOT / 'provenance/collection_origins.json'),
                  record(ROOT / 'provenance/launch_seal.json'), record(ROOT / 'provenance/cpu_gate.json')]
    artifacts += [record(p) for task in metrics.task.unique() for folder in ('results', 'plots')
                  for p in (ROOT / task / folder).glob('*') if p.is_file()]
    release = {'status': 'complete', 'code_identity': code_identity(),
        'scope': 'execution_collection_only', 'paper_ready': False, 'new_final_heads': len(fits),
        'metric_cells': len(metrics), 'historical_cox_folds_reused': 0 if transfer else 250, 'historical_cox_refits': 0,
        'bic_included': True, 'raw_L2_used_in_main_results': False, 'files': artifacts,
        'remaining_reviews': ['paired_uncertainty', 'TD_AUC_horizon_feasibility',
                              'independent_full_metric_and_rendered_figure_review', 'bilinear_optimization_sensitivity']}
    if transfer:
        from publish_transfer import publish, transfer_pairs

        paired, controls = transfer_pairs(metrics, predictions)
        corrections = [record(path) for path in sorted(correction_paths)]
        release.update(design='tcga-external', jobs=len(jobs), prediction_rows=len(predictions),
                       paired_metric_cells=len(paired), controls=controls, pooled_corrections=corrections)
        artifacts.extend([record(path) for path in fit_files] + corrections)
        artifacts.sort(key=lambda item: item['path'])
        receipt = ROOT / 'provenance/verified_collection.json'
        staged = {**release, 'status': 'verified'}
        if receipt.is_file():
            previous = read_json(receipt)
            if previous != staged:
                raise RuntimeError('Verified transfer collection changed during resume')
            for item in previous['files']:
                check_record(item)
        else:
            atomic_json(receipt, staged)
        release['publications'] = publish(jobs, fits, metrics, predictions, paired, receipt, controls)
        release['files'] = [*artifacts, record(receipt)]
    atomic_json(ROOT / 'provenance/release.json', release)
    print(f'Verified {len(fits)} heads and {len(metrics)} metric cells', flush=True)


if __name__ == '__main__':
    main()
