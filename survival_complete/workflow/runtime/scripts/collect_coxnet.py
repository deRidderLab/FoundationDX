#!/usr/bin/env python3
"""Evaluate saved fixed Coxnet risks and publish the primary baseline views."""

import fcntl
from functools import lru_cache
from html import escape
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import core, coxnet_publication as publication, datasets
from run_coxnet import (MODEL, LOSS, checked, fit_directory, identity, jobs, partition,
                        partition_identity, sources, verified_preparation)


BIC_MODELS = {'raw_glmnet_cox_bic_alpha05', 'historical_glmnet_cox_bic_alpha05',
              'skcm_glmnet_cox_bic_alpha05'}
PREDICTION_KEY = ['task', 'branch', 'cohort', 'correction', 'sample_id']
METRIC_KEY = PREDICTION_KEY[:-1]


@lru_cache(maxsize=4)
def restricted_panel(task):
    for item in datasets.inventory(task):
        path = core.cohort_input_directory(task, item['dataset_id'], 'penalized_cox') / 'preprocessing.json'
        if core.read_json(core.verify_input(path)).get('source_panel_restricted', False):
            return True
    return False


def collect_fits(schedule, prepared):
    predictions, coverage, receipts = [], [], []
    root = core.SHARED
    for job in schedule:
        folder = fit_directory(job)
        ident = identity(job, prepared)
        if not core.is_complete(folder, ident):
            raise RuntimeError(f"Missing fixed Coxnet fit {job['job_id']}")
        marker = publication.record(folder / 'complete.json', root)
        receipts.append(marker)
        train, target = partition(job)
        pred = pd.read_csv(folder / 'predictions.csv', dtype={'sample_id': str}, float_precision='round_trip')
        meta = core.read_json(folder / 'fit_meta.json')
        audit = meta['input_audit']
        corrected = sources()['combat'].get(job['job_id'], {})
        transductive = job['correction'] == 'combat_transductive'
        if (pred.sample_id.tolist() != target.sample_id.tolist() or not pred.fold.eq(job['fold']).all()
                or not np.isfinite(pred.risk).all() or meta['job'] != job or meta['model'] != MODEL
                or meta['risk_sets'] != 'pooled' or meta['software'] != prepared['software']
                or meta['split_identity'] != partition_identity(train, target)
                or meta['split_identity'] != prepared['splits'][job['job_id']]
                or meta['n_training'] != len(train) or meta['training_events'] != int(train.event.sum())
                or meta['test_outcomes_used_for_fitting'] or meta['inner_cv'] or not meta['prediction_replay']
                or audit['arm'] != job['correction'] or audit['outcomes_used']
                or audit['heldout_expression_used'] != transductive or audit.get('receipt') != corrected.get('marker')):
            raise RuntimeError(f"Inconsistent completed fit {job['job_id']}")
        convergence = meta['convergence']
        recipe = core.config()['coxnet']
        if (convergence['l1_ratio'] != recipe['l1_ratio'] or convergence['alpha_fraction'] != recipe['alpha_fraction']
                or not np.isclose(convergence['alpha'], convergence['alpha_max'] * recipe['alpha_fraction'], rtol=1e-12, atol=0)
                or convergence['nonzero_genes'] <= 0
                or convergence['attempts'][-1]['relative_kkt_residual'] > recipe['relative_kkt_tolerance']):
            raise RuntimeError(f"Fixed penalty or convergence differs for {job['job_id']}")
        origin = {'source_run': core.ROOT.relative_to(root).as_posix(), 'source_code_identity': core.code_identity(),
                  'source_job_id': job['job_id'], 'source_job_identity': ident,
                  'source_completion_sha256': marker['sha256'], 'input_correction': audit.get('receipt', 'none'),
                  'head_sha256': core.sha256(folder / 'head.npz')}
        labels = target[['sample_id', 'patient_id', 'time', 'event', 'endpoint', 'time_unit', 'dataset_id']].reset_index(drop=True)
        predictions.append(labels.rename(columns={'dataset_id': 'cohort'}).assign(
            task=job['task'], branch=job['branch'], risk=pred.risk, fold=pred.fold, family='penalized_cox',
            model=MODEL, state='fixed', head='coxnet', route='native_source_coordinate',
            correction=job['correction'], source_set='fixed_sksurv_coxnet', loss_id=LOSS,
            bridge_expression_transductive=False, combat_expression_transductive=transductive,
            source_panel_restricted=job['branch'] != 'tcga' and restricted_panel(job['task']), **origin))
        coverage.append({'view': job['view'], 'task': job['task'], 'branch': job['branch'], 'job_id': job['job_id'],
                         'model': MODEL, 'correction': job['correction'], 'fold': job['fold'],
                         'fit_directory': folder.relative_to(root).as_posix(), 'training_n': len(train),
                         'training_events': int(train.event.sum()), 'test_n': len(target), 'source_genes': meta['source_genes'],
                         'retained_genes': meta['retained_genes'], 'nonzero_genes': convergence['nonzero_genes'],
                         'alpha': convergence['alpha'], 'alpha_max': convergence['alpha_max'],
                         'relative_kkt_residual': convergence['attempts'][-1]['relative_kkt_residual'], **origin})
    pred = pd.concat(predictions, ignore_index=True)
    if pred.duplicated(PREDICTION_KEY).any() or len(coverage) != publication.COUNTS['fits']:
        raise RuntimeError('Duplicate or missing fixed Coxnet predictions or fits')
    return pred, pd.DataFrame(coverage), receipts


def read_table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def new_rows(frame, view):
    if view.endswith('_lodo'):
        task, branch = view.removesuffix('_lodo'), 'lodo'
    elif view == 'tcga':
        task = branch = 'tcga'
    else:
        branch = 'external'
        task = view.removesuffix('_oneModel')
    return frame.loc[frame.task.eq(task) & frame.branch.eq(branch)]


def check_reference(new, previous, keys, strings=(), numbers=()):
    """Validate identical scoring populations and horizon support against saved BIC."""
    left = new.set_index(keys, verify_integrity=True).sort_index()
    right = previous.loc[previous.model.isin(BIC_MODELS)].set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(left.index, right.index)
    for name in strings:
        np.testing.assert_array_equal(left[name], right[name])
    for name in numbers:
        np.testing.assert_allclose(pd.to_numeric(left[name], errors='coerce'),
                                   pd.to_numeric(right[name], errors='coerce'), rtol=1e-12, atol=1e-12)


def write_table(frame, path):
    frame.to_csv(path, index=False)


def build_views(stage, new_pred, new_metrics, coverage):
    all_predictions, all_metrics, links = [], [], []
    for view, entries in sources()['previous'].items():
        raw_predictions = new_rows(new_pred, view)
        raw_metrics = new_rows(new_metrics, view)
        previous_pred = pd.concat([read_table(checked(entry['predictions.csv.gz'])) for entry in entries], ignore_index=True)
        previous_metrics = pd.concat([read_table(checked(entry['metrics.csv'])) for entry in entries], ignore_index=True)
        if len(raw_metrics) != sources()['metric_counts'][view]:
            raise RuntimeError(f'Wrong fixed Coxnet metric count for {view}')
        check_reference(raw_predictions, previous_pred, PREDICTION_KEY,
                        strings=('patient_id', 'event', 'fold', 'endpoint', 'time_unit'), numbers=('time',))
        check_reference(raw_metrics, previous_metrics, METRIC_KEY,
                        strings=('endpoint', 'time_unit'), numbers=('horizon', 'n_patients', 'n_events', 'n_cases', 'n_future_controls'))
        if set(raw_predictions) != set(previous_pred) or set(raw_metrics) != set(previous_metrics):
            raise RuntimeError(f'Benchmark table schema differs for {view}')
        pred = pd.concat([raw_predictions, previous_pred], ignore_index=True)
        metrics = pd.concat([raw_metrics, previous_metrics], ignore_index=True)
        if (pred.duplicated(PREDICTION_KEY + ['model', 'route']).any()
                or metrics.duplicated(METRIC_KEY + ['model', 'route']).any()):
            raise RuntimeError(f'Duplicate published identities for {view}')
        all_predictions.append(pred)
        all_metrics.append(metrics)
        branch = stage / view / 'results'
        branch.mkdir(parents=True)
        write_table(pred, branch / 'predictions.csv.gz')
        write_table(metrics, branch / 'metrics.csv')
        fits = coverage.loc[coverage.view.eq(view)]
        write_table(fits, branch / 'fit_coverage.csv')
        group = 'by_cancer' if view == 'tcga' else 'by_cohort'
        links.append(f'<h2>{escape(view)}</h2><p><a href="{escape(view)}/results/metrics.csv">Metrics</a> · '
                     f'<a href="{escape(view)}/results/fit_coverage.csv">Fixed Coxnet fits</a></p><ul>')
        for cohort in sorted(raw_metrics.cohort.unique()):
            name = cohort.removeprefix('TCGA_') if view == 'tcga' else cohort
            if not name or Path(name).name != name or name in ('.', '..'):
                raise ValueError(f'Unsafe evaluation cohort name: {cohort}')
            relative = Path(view) / 'outputs' / group / name
            destination = stage / relative
            destination.mkdir(parents=True)
            write_table(pred.loc[pred.cohort.eq(cohort)], destination / 'predictions.csv.gz')
            write_table(metrics.loc[metrics.cohort.eq(cohort)], destination / 'metrics.csv')
            fit_ids = set(raw_predictions.loc[raw_predictions.cohort.eq(cohort), 'source_job_id'])
            write_table(fits.loc[fits.job_id.isin(fit_ids)], destination / 'fit_index.csv')
            href = escape(relative.as_posix(), quote=True)
            links.append(f'<li>{escape(name)} · <a href="{href}/metrics.csv">metrics</a> · '
                         f'<a href="{href}/predictions.csv.gz">predictions</a> · <a href="{href}/fit_index.csv">fits</a></li>')
        links.append('</ul>')
    write_table(pd.concat(all_predictions, ignore_index=True), stage / 'predictions.csv.gz')
    write_table(pd.concat(all_metrics, ignore_index=True), stage / 'metrics.csv')
    write_table(coverage, stage / 'fit_coverage.csv')
    for name, source in sources()['tcga_fold_tables'].items():
        new = read_table(core.ROOT / 'reports' / name)
        old = read_table(checked(source))
        if len(new) != publication.COUNTS['tcga_folds'] or set(new) != set(old):
            raise RuntimeError(f'Invalid TCGA fold table {name}')
        write_table(pd.concat([new, old], ignore_index=True), stage / 'tcga/results' / name)
    (stage / 'index.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>M1000 survival baseline</title>'
        '<h1>M1000 survival baseline</h1><p>Primary raw-expression model: fixed Coxnet '
        '(L1 ratio 0.10, alpha 10% of the training-fold null threshold). '
        'The LODO Coxnet fit pools training risk sets.</p>'
        '<p><a href="metrics.csv">All metrics</a> · <a href="predictions.csv.gz">All predictions</a> · '
        '<a href="fit_coverage.csv">Fit coverage</a></p>' + '\n'.join(links) + '</html>\n')


def publish(predictions, metrics, coverage, receipts):
    root = core.SHARED
    destination = publication.checked_path(root, publication.DESTINATION)
    run = core.ROOT.relative_to(root).as_posix()
    details = {'schema': publication.SCHEMA, 'status': 'complete', 'run': run, 'primary_model': MODEL,
               'launch_identity': core.code_identity(), 'counts': dict(publication.COUNTS, predictions=len(predictions)),
               'input_records': publication.record(core.ROOT / 'config/input_records.json', root),
               'fit_receipts': receipts}
    with (destination.parent / '.fixed_coxnet_publication.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = publication.active(root)
        if active is not None and active['run'] != run:
            raise RuntimeError('Another verified fixed Coxnet run is already active')
        if destination.exists():
            old = publication.verify_views(destination)
            if {key: old[key] for key in details} != details:
                raise RuntimeError('Existing fixed Coxnet publication has a different fit or input identity')
        else:
            with tempfile.TemporaryDirectory(prefix='.coxnet_fixed-', dir=destination.parent) as temporary:
                stage = Path(temporary)
                build_views(stage, predictions, metrics, coverage)
                files = [publication.record(path, stage) for path in sorted(stage.rglob('*')) if path.is_file()]
                publication.write_json(stage / 'release.json', {**details, 'files': files})
                publication.verify_views(stage)
                os.replace(stage, destination)
        pointer = {'schema': publication.SCHEMA, 'run': run, 'primary_model': MODEL,
                   'counts': details['counts'], 'index': (publication.DESTINATION / 'index.html').as_posix(),
                   'publication': publication.record(destination / 'release.json', root)}
        core.atomic_json(core.ROOT / 'provenance/release.json', pointer)
        publication.write_json(root / publication.ACTIVE, pointer)
    return publication.active(root, verify=True)


def main():
    core.require_slurm()
    prepared = verified_preparation()
    predictions, coverage, receipts = collect_fits(jobs(), prepared)
    reports = core.ROOT / 'reports'
    reports.mkdir(exist_ok=True)
    for task in predictions.task.unique():
        (core.ROOT / task / 'results').mkdir(parents=True, exist_ok=True)
    write_table(predictions, reports / 'predictions.csv.gz')
    write_table(coverage, reports / 'fit_coverage.csv')
    subprocess.run([core.config()['rscript'], str(core.ROOT / 'scripts/evaluate.R'), str(core.ROOT)], check=True)
    metrics = read_table(reports / 'metrics.csv')
    if len(metrics) != publication.COUNTS['metric_cells'] or not metrics.model.eq(MODEL).all():
        raise RuntimeError('Incomplete saved-prediction evaluation')
    # Read strings for the merged release so legacy metric and risk digits are preserved.
    pointer = publish(read_table(reports / 'predictions.csv.gz'), metrics, coverage, receipts)
    print(f"Published {pointer['counts']} to {pointer['index']}", flush=True)


if __name__ == '__main__':
    main()
