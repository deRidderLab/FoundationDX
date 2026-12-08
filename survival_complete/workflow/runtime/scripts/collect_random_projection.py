#!/usr/bin/env python3
"""Evaluate saved projection risks and publish the six verified survival views."""

import argparse
from collections import Counter
import fcntl
from html import escape
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import core, datasets, random_projection as rp, random_projection_design as design
from common import random_projection_publication as publication
from common import training
from scripts.run_random_projection import GATE, audit_splits, fit_directory, identity, jobs, partition, sources, verified_gate


COMPARATORS = {'epoch0': 'm1000_epoch0_bilinear', 'step558000': 'm1000_step558000_bilinear'}


def read_table(path):
    return pd.read_csv(path, dtype={'sample_id': str, 'patient_id': str}, float_precision='round_trip')


def write_table(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format='%.17g')


def histories_match(history, epochs, n, mode):
    return len(history) == epochs and all(
        row['epoch'] == epoch and row['risk_set_n'] == n and row['risk_set_mode'] == mode
        and row['optimizer_steps'] == 1 and np.isfinite(row['cox_loss'])
        for epoch, row in enumerate(history, 1))


def collect_fits(gate):
    clinical = {task: datasets.labels(task) for task in design.TASKS}
    pred, coverage, receipts = [], [], []
    for job in jobs():
        folder = fit_directory(job)
        ident = identity(job, gate)
        if not core.is_complete(folder, ident):
            raise RuntimeError(f'Missing random-projection fit: {folder}')
        head = folder / 'fits/bilinear'
        meta = core.read_json(head / 'fit_meta.json')
        result = read_table(head / 'predictions.csv')
        train, test = partition(job, clinical[job['task']])
        plans, split = audit_splits(job, train, test)
        ids, target = train.sample_id.tolist(), test.sample_id.tolist()
        lodo = job['branch'] == 'lodo'
        mode = 'stratified_full' if lodo else 'pooled_full'
        epochs = 10 if lodo else 18
        arm = job['correction']
        pooled = arm == 'combat_transductive'
        cache = sources()['combat'].get(job['job_id'], {})

        def check_audit(audit, tag, training_ids):
            correction = cache.get('global' if pooled else tag, {}).get('marker')
            if (audit['projection'] != gate['projection'] or audit['correction'] != arm
                    or audit['outcomes_used'] is not False or audit['route'] != 'direct'
                    or audit['heldout_expression_used_for_combat'] is not pooled
                    or audit['combat_receipt'] != correction or audit['active_genes'] < 1
                    or audit['scaler_training_id_sha256'] != rp.line_hash(training_ids)
                    or core.check_record(audit['scaler']) != folder / 'features' / tag / 'scaler.npz'):
                raise RuntimeError(f'Scaling or correction provenance differs at {folder}/{tag}')

        grid = training.grid('bilinear', job)
        marker = folder / 'complete.json'
        if (core.read_json(marker)['saved_head_and_scaler_replay'] is not True
                or split != gate['splits'][job['job_id']] or meta['job'] != job or meta['head'] != 'bilinear'
                or meta['train_ids'] != ids or meta['test_ids'] != target or meta['inner_fold_plan'] != plans
                or meta['selected'] not in grid or meta['final_epochs'] != epochs or meta['final_seed'] != 42
                or meta['training_events'] != int(train.event.sum()) or meta['n_training'] != len(train)
                or meta['loss_id'] != 'breslow_event_mean_v1' or meta['test_outcomes_used_for_fitting']
                or not meta['prediction_replay'] or not histories_match(meta['history'], epochs, len(train), mode)
                or result.sample_id.tolist() != target or result.sample_id.duplicated().any()
                or not result.fold.eq(0).all() or not np.isfinite(result.risk).all()):
            raise RuntimeError(f'Completed fit differs from the sealed random-projection recipe: {folder}')
        check_audit(meta['input_audit'], 'fold0_outer', ids)
        trials = core.read_json(head / 'selection_trials.json')
        expected = [(plan, index) for plan in plans for index in range(len(grid))]
        if len(trials) != len(expected):
            raise RuntimeError(f'Incomplete inner rank trials: {folder}')
        for trial, (plan, index) in zip(trials, expected):
            number, inner_ids = plan['inner_fold'], plan['train_ids']
            if (trial['grid_index'] != index or trial['params'] != grid[index] or trial['inner_fold'] != number
                    or trial['seed'] != 456 + index * 1000 + number or trial['train_ids'] != inner_ids
                    or trial['validation_ids'] != plan['validation_ids']
                    or not histories_match(trial['history'], 10, len(inner_ids), mode)):
                raise RuntimeError(f'Unexpected rank-selection trial at {folder}/{number}')
            check_audit(trial['input_audit'], f'fold0_inner{number}', inner_ids)

        receipt = publication.record(marker, core.SHARED)
        receipts.append(receipt)
        origin = {'source_run': core.ROOT.relative_to(core.SHARED).as_posix(), 'source_code_identity': gate['code_identity'],
                  'source_job_id': job['job_id'], 'source_job_identity': ident,
                  'source_completion_sha256': receipt['sha256'], 'head_sha256': meta['head_sha256']}
        labels = test[['sample_id', 'patient_id', 'time', 'event', 'endpoint', 'time_unit', 'dataset_id']]
        pred.append(labels.rename(columns={'dataset_id': 'cohort'}).assign(
            view=job['view'], task=job['task'], branch=job['branch'], risk=result.risk, fold=result.fold,
            family=job['family'], state=job['state'], head='bilinear', model=design.MODEL, route='direct',
            correction=arm, source_set='random_projection_survival', loss_id=meta['loss_id'],
            bridge_expression_transductive=False, combat_expression_transductive=pooled,
            source_panel_restricted=False, **origin))
        coverage.append({'view': job['view'], 'task': job['task'], 'branch': job['branch'], 'correction': arm,
                         'job_id': job['job_id'], 'reference_job_id': job['source_job_id'],
                         'heldout_group': job.get('heldout_group', ''), 'rank': meta['selected']['rank'],
                         'inner_cindex': meta['inner_cindex'], 'training_n': len(train),
                         'training_events': int(train.event.sum()), 'test_n': len(test), 'final_epochs': epochs,
                         'risk_sets': mode, 'active_genes': meta['input_audit']['active_genes'],
                         'fit_directory': head.relative_to(core.SHARED).as_posix(),
                         'scaler': meta['input_audit']['scaler']['path'], 'projection_sha256': gate['projection']['sha256'],
                         **origin})
    frame = pd.concat(pred, ignore_index=True)
    if (frame.duplicated(design.SCORE_KEY).any() or Counter(frame.view) != design.PREDICTIONS
            or Counter(row['view'] for row in coverage) != design.FITS):
        raise RuntimeError('Random-projection prediction or fit coverage differs')
    return frame, pd.DataFrame(coverage), receipts


def match_reference(candidate, reference, key, exact, numeric):
    joined = [frame.set_index(key, verify_integrity=True).sort_index() for frame in (candidate, reference)]
    a, b = joined
    pd.testing.assert_index_equal(a.index, b.index)
    pd.testing.assert_frame_equal(a[list(exact)], b[list(exact)], check_exact=True, check_dtype=False)
    np.testing.assert_allclose(a[list(numeric)].to_numpy(float), b[list(numeric)].to_numpy(float),
                               rtol=0, atol=1e-12, equal_nan=True)
    return b.reindex(candidate.set_index(key).index)


def matched_comparisons(predictions, metrics, previous):
    ordered = [*design.METRIC_KEY, 'view', 'endpoint', 'time_unit', 'policy', 'status',
               'horizon', 'n_patients', 'n_events', 'n_cases', 'n_future_controls']
    report = metrics[ordered].copy()
    report['projection_cindex'] = metrics.cindex
    report['projection_auc'] = metrics.estimate
    for state, model in COMPARATORS.items():
        risk_refs, metric_refs = [], []
        for view, tables in previous.items():
            for table in tables:
                risks = read_table(rp.checked(table['predictions.csv.gz']))
                scores = read_table(rp.checked(table['metrics.csv']))
                risk_refs.append(risks.loc[risks.model.eq(model) & risks.route.eq('direct')].assign(view=view))
                metric_refs.append(scores.loc[scores.model.eq(model) & scores.route.eq('direct')].assign(view=view))
        match_reference(predictions, pd.concat(risk_refs), design.SCORE_KEY,
                        ('view', 'patient_id', 'event', 'fold', 'endpoint', 'time_unit'), ('time',))
        matched = match_reference(metrics, pd.concat(metric_refs), design.METRIC_KEY,
                                  ('view', 'endpoint', 'time_unit', 'policy', 'status', 'n_patients',
                                   'n_events', 'n_cases', 'n_future_controls'), ('horizon',))
        report[f'm1000_{state}_cindex'] = matched.cindex.to_numpy()
        report[f'm1000_{state}_auc'] = matched.estimate.to_numpy()
        report[f'projection_minus_{state}_cindex'] = report.projection_cindex - report[f'm1000_{state}_cindex']
        report[f'projection_minus_{state}_auc'] = report.projection_auc - report[f'm1000_{state}_auc']
    return report


def build_views(stage, predictions, metrics, comparisons, coverage):
    data = {'predictions.csv.gz': predictions, 'metrics.csv': metrics,
            'comparisons.csv': comparisons, 'fit_coverage.csv': coverage}
    for name, table in data.items():
        write_table(table, stage / name)
    rows = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Random-projection survival baseline</title>',
            '<h1>Random-projection survival baseline</h1>',
            '<p>Fixed 128-dimensional gene vectors, training-only scaling, and low-rank bilinear Cox heads.</p>',
            '<p><a href="metrics.csv">Metrics</a> · <a href="comparisons.csv">Matched M1000 comparisons</a> · '
            '<a href="predictions.csv.gz">Predictions</a> · <a href="fit_coverage.csv">Fit coverage</a> · '
            '<a href="release.json">Release receipt</a></p>']
    for view in design.VIEWS:
        for name, table in data.items():
            write_table(table.loc[table.view.eq(view)], stage / view / 'results' / name)
        rows.extend([f'<h2>{escape(view)}</h2>',
                     f'<p><a href="{view}/results/comparisons.csv">Matched comparisons</a></p><ul>'])
        view_scores = predictions.loc[predictions.view.eq(view)]
        for cohort in sorted(view_scores.cohort.unique()):
            if cohort in ('', '.', '..') or Path(cohort).name != cohort:
                raise ValueError(f'Invalid cohort name: {cohort}')
            rel = Path(view) / 'outputs/by_cohort' / cohort
            for name in ('predictions.csv.gz', 'metrics.csv', 'comparisons.csv'):
                table = data[name]
                write_table(table.loc[table.view.eq(view) & table.cohort.eq(cohort)], stage / rel / name)
            fit_ids = view_scores.loc[view_scores.cohort.eq(cohort), 'source_job_id']
            write_table(coverage.loc[coverage.job_id.isin(fit_ids)], stage / rel / 'fit_index.csv')
            path = escape(rel.as_posix(), quote=True)
            rows.append(f'<li>{escape(cohort)} · <a href="{path}/comparisons.csv">comparisons</a> · '
                        f'<a href="{path}/predictions.csv.gz">predictions</a> · '
                        f'<a href="{path}/fit_index.csv">fits</a></li>')
        rows.append('</ul>')
    (stage / 'index.html').write_text('\n'.join([*rows, '</html>', '']))


def publish(predictions, metrics, comparisons, coverage, receipts, gate):
    root = core.SHARED
    destination = publication.checked_path(root, publication.DESTINATION)
    run = core.ROOT.relative_to(root).as_posix()
    def record(path):
        return publication.record(path, root)

    details = {'schema': design.SCHEMA, 'status': 'complete', 'model': design.MODEL, 'run': run,
               'launch_identity': gate['code_identity'], 'counts': design.COUNTS, 'fit_receipts': receipts,
               'projection': record(core.check_record(gate['projection'])),
               'genes': record(core.check_record(gate['genes'])), 'cpu_gate': record(GATE),
               'inputs': record(core.ROOT / 'config/input_records.json')}
    lock_path = publication.checked_path(root, 'reports/.random_projection_publication.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = publication.active(root)
        if active is not None and active['run'] != run:
            raise RuntimeError('A different random-projection release is already active')
        if destination.exists():
            old = publication.verify_views(destination)
            if any(old[key] != value for key, value in details.items()):
                raise RuntimeError('Existing random-projection publication belongs to different fits')
        else:
            with tempfile.TemporaryDirectory(prefix='.random_projection-', dir=destination.parent) as temporary:
                stage = Path(temporary) / 'publish'
                stage.mkdir()
                build_views(stage, predictions, metrics, comparisons, coverage)
                files = [publication.record(path, stage) for path in sorted(stage.rglob('*')) if path.is_file()]
                publication.write_json(stage / 'release.json', {**details, 'files': files})
                publication.verify_views(stage)
                os.replace(stage, destination)
        pointer = {'schema': design.SCHEMA, 'model': design.MODEL, 'run': run, 'counts': design.COUNTS,
                   'index': (publication.DESTINATION / 'index.html').as_posix(),
                   'publication': record(destination / 'release.json')}
        core.atomic_json(core.ROOT / 'provenance/release.json', pointer)
        publication.write_json(publication.checked_path(root, publication.ACTIVE), pointer)
    publication.active(root, verify=True)
    return pointer


def evaluate(predictions):
    report_root = core.ROOT / 'reports'
    write_table(predictions, report_root / 'predictions.csv.gz')
    for task in design.TASKS:
        (core.ROOT / task / 'results').mkdir(parents=True, exist_ok=True)
    subprocess.run([core.config()['rscript'], '--vanilla', str(core.ROOT / 'scripts/evaluate.R'), str(core.ROOT)],
                   check=True)
    scores = read_table(report_root / 'metrics.csv')
    views = predictions[[*design.METRIC_KEY, 'view']].drop_duplicates()
    scores = scores.merge(views, how='outer', on=design.METRIC_KEY, validate='one_to_one')
    unavailable = scores.task.eq('colon') & scores.cohort.eq('GSE33113')
    if (Counter(scores.view) != design.CELLS or not scores.model.eq(design.MODEL).all()
            or not scores.cindex.between(0, 1).all() or unavailable.sum() != 2
            or not scores.loc[unavailable, 'status'].eq('not_estimable_under_locked_horizon_policy').all()
            or scores.loc[unavailable, 'estimate'].notna().any()
            or not scores.loc[~unavailable, 'status'].eq('ok').all()
            or not scores.loc[~unavailable, 'estimate'].between(0, 1).all()):
        raise RuntimeError('C-index or AUC coverage differs from the matched reference')
    write_table(scores, report_root / 'metrics.csv')
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    core.require_slurm()
    gate = verified_gate()
    predictions, coverage, receipts = collect_fits(gate)
    metrics = evaluate(predictions)
    comparisons = matched_comparisons(predictions, metrics, sources()['previous'])
    pointer = publish(predictions, metrics, comparisons, coverage, receipts, gate)
    print(f'Published {design.COUNTS} to {pointer["index"]}', flush=True)


if __name__ == '__main__':
    main()
