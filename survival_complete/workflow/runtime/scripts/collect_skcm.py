"""Verify the expanded SKCM metrics and stage the merged TCGA presentation."""

import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

from common import core, skcm_design
from common.execution import verify_source


STAGE = 'publication_staging'
RECEIPT = 'provenance/verified_collection.json'


def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def replace_skcm_rows(previous, replacement, destination):
    fields, rows = read_csv(previous)
    other_fields, new = read_csv(replacement)
    if fields != other_fields or not new or {row['cohort'] for row in new} != {'TCGA_SKCM'}:
        raise RuntimeError(f'Unexpected SKCM replacement schema: {replacement}')
    seen = False
    merged = []
    for row in rows:
        if row['cohort'] == 'TCGA_SKCM':
            if not seen:
                merged.extend(new)
                seen = True
        else:
            merged.append(row)
    if not seen:
        raise RuntimeError(f'Original TCGA table is missing SKCM: {previous}')
    opener = gzip.open if destination.suffix == '.gz' else open
    with opener(destination, 'wt', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)
    if read_csv(destination) != (fields, merged):
        raise RuntimeError(f'TCGA output round trip changed: {destination}')


def verify_results():
    root = core.ROOT
    reports = root / 'reports'
    base = core.tcga_input_directory('SKCM')
    expected = core.read_json(root / 'provenance/prepared.json')['counts']
    truth = pd.read_csv(core.verify_input(base / 'labels.csv')).set_index('sample_id')
    folds = pd.read_csv(core.verify_input(base / 'fold_assignments.csv'))
    test = folds[folds.split.eq('test')].set_index('patient_id').fold
    predictions = pd.read_csv(reports / 'predictions.csv.gz', float_precision='round_trip')
    coverage = pd.read_csv(reports / 'fit_coverage.csv')
    metrics = pd.read_csv(reports / 'metrics.csv', float_precision='round_trip')
    if (len(predictions) != expected['predictions'] or len(coverage) != expected['new_final_heads']
            or len(metrics) != expected['metric_cells'] or metrics.model.nunique() != expected['metric_cells']
            or set(predictions.model) != set(metrics.model) or set(metrics.cohort) != {'TCGA_SKCM'}
            or not metrics.n_patients.eq(len(truth)).all() or not metrics.n_events.eq(truth.event.sum()).all()
            or not np.isfinite(metrics[['cindex', 'estimate']]).all().all()):
        raise RuntimeError('Incomplete expanded SKCM result coverage or metrics')
    for _, model_rows in predictions.groupby('model'):
        predicted = model_rows.set_index('sample_id', verify_integrity=True)
        if set(predicted.index) != set(truth.index) or set(predicted.cohort) != {'TCGA_SKCM'}:
            raise RuntimeError('SKCM out-of-fold population mismatch')
        np.testing.assert_array_equal(predicted.patient_id.to_numpy(), predicted.index.to_numpy())
        np.testing.assert_array_equal(predicted.fold, test.loc[predicted.index])
        np.testing.assert_array_equal(predicted[['event', 'time']], truth.loc[predicted.index, ['event', 'time']])
        if not np.isfinite(predicted.risk).all():
            raise RuntimeError('Nonfinite SKCM held-out risk')
    # Independently reload the saved OOF predictions in the production evaluator.
    fields = ('metrics.csv', 'tcga_cindex_by_fold.csv', 'tcga_fold_standardization.csv')
    with tempfile.TemporaryDirectory(dir=root / 'cache', prefix='skcm-evaluation-') as name:
        scratch = core.local(name)
        for directory in ('scripts', 'reports', 'tcga/results'):
            (scratch / directory).mkdir(parents=True)
        shutil.copyfile(root / 'scripts/figure_helpers.R', scratch / 'scripts/figure_helpers.R')
        shutil.copyfile(reports / 'predictions.csv.gz', scratch / 'reports/predictions.csv.gz')
        subprocess.run([core.config()['rscript'], str(root / 'scripts/evaluate.R'), str(scratch)], check=True)
        for name in fields:
            if (reports / name).read_bytes() != (scratch / 'reports' / name).read_bytes():
                raise RuntimeError(f'SKCM metrics differ from the saved-prediction replay: {name}')
    return expected


def write_browse_index(reports, destination):
    from build_browse import INDEX_FIELDS, PROVENANCE_FIELDS

    _, coverage = read_csv(reports / 'fit_coverage.csv')
    _, predictions = read_csv(reports / 'predictions.csv.gz')
    by_fit = defaultdict(list)
    for row in predictions:
        by_fit[(row['source_job_id'], row['head'], row['fold'])].append(row)
    cohort = json.dumps(['TCGA_SKCM'])
    with destination.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, INDEX_FIELDS, extrasaction='ignore')
        writer.writeheader()
        for fit in coverage:
            key = (fit['job_id'], fit['head'], fit['fold'])
            scored = by_fit.pop(key)
            sample = scored[0]
            if (len(scored) != int(fit['test_n']) or
                    any(fit[field] != sample[field] for field in PROVENANCE_FIELDS)):
                raise RuntimeError(f'Fit index and prediction provenance differ: {key}')
            fit_path = Path(fit['fit_directory'])
            writer.writerow({**sample, **fit, 'artifact_kind': 'saved_fit',
                'job_directory': str(fit_path.parents[2]), 'prediction_file': str(fit_path / 'predictions.csv'),
                'browse_link': skcm_design.browse_alias(fit['family'], fit['state']),
                'shared_fit_cohorts': cohort, 'evaluated_cohorts_for_route': cohort,
                'cohort_prediction_n': len(scored), 'cohort_events': sum(int(row['event']) for row in scored)})
        if by_fit:
            raise RuntimeError('Held-out SKCM predictions lack matching browse rows')


def prepare_stage(stage):
    root = core.ROOT
    reports = root / 'reports'
    for relative in (*skcm_design.REPLACED_FILES, *skcm_design.NEW_FILES):
        (stage / relative).parent.mkdir(parents=True, exist_ok=True)
    write_browse_index(reports, stage / skcm_design.SKCM_VIEW / 'fit_index.csv')
    for name in ('metrics.csv', 'predictions.csv.gz'):
        shutil.copyfile(reports / name, stage / skcm_design.SKCM_VIEW / name)
    shutil.copyfile(core.tcga_input_directory('SKCM') / 'cohort_audit.json',
                    stage / skcm_design.SKCM_VIEW / 'cohort_audit.json')
    for name in ('metrics.csv', 'predictions.csv.gz'):
        replace_skcm_rows(core.SHARED / 'tcga/results' / name, reports / name, stage / 'tcga/results' / name)
    for name in ('tcga_cindex_by_fold.csv', 'tcga_fold_standardization.csv'):
        replace_skcm_rows(core.SHARED / 'reports' / name, reports / name, stage / 'tcga/results' / name)
    subprocess.run([core.config()['python'], '-B', str(root / 'scripts/plot.py'),
                    '--skcm-publication', str(stage)], check=True)
    table = pd.read_csv(stage / 'tcga/results/metrics.csv', float_precision='round_trip')
    table['model'] = table.model.replace(skcm_design.COX_MODEL_TO_COMPARISON)
    keys = ['cohort', 'model', 'correction']
    for metric in ('cindex', 'estimate'):
        figure = pd.read_csv(stage / f'tcga/plots/{metric}_direct_none.csv', float_precision='round_trip')
        pd.testing.assert_frame_equal(figure.set_index(keys).sort_index()[[metric]],
                                      table.set_index(keys).sort_index()[[metric]], check_exact=True)
    (stage / 'tcga/README.md').write_text(
        '# TCGA in-domain PFS\n\n'
        'The active [results](results/) and [plots](plots/) contain the expanded '
        '[SKCM benchmark](outputs/by_cancer/SKCM/) with primary and metastatic expression. '
        'The SKCM raw-expression Cox methods were refitted on the expanded folds.\n\n'
        'The [publication receipt](../provenance/skcm_publication.json) identifies '
        'the saved SKCM run and archived primary-only view. '
        'The [original consolidated reports](../reports/) document the historical benchmark release.\n',
        encoding='utf-8',
    )


def verify_and_publish():
    counts = verify_results()
    stage = core.ROOT / STAGE
    prepare_stage(stage)
    units = []
    for job in core.read_json(core.ROOT / 'config/jobs.json'):
        _, output = verify_source(job)
        units.append({'job': job, 'completion': core.record(output / 'complete.json')})
    core.atomic_json(core.ROOT / RECEIPT, {
        'status': 'verified', 'design': skcm_design.DESIGN, 'run_id': core.ROOT.name,
        'code_identity': core.code_identity(), 'counts': counts, 'units': units,
        'inputs': [core.record(core.ROOT / 'provenance' / name) for name in
                   ('prepared.json', 'staging.json', 'cpu_gate.json', 'skcm_glmnet_runtime.json')],
        'files': [core.record(stage / relative) for relative in (*skcm_design.REPLACED_FILES, *skcm_design.NEW_FILES)],
        'saved_prediction_metrics_replayed': True,
    })
    publish()


def publish():
    receipt = core.ROOT / RECEIPT
    publication = core.SHARED / 'provenance/skcm_publication.json'
    worker = core.SHARED / 'workflow/skcm_publication.py'
    if core.sha256(worker) != core.sha256(core.ROOT / 'scripts/publish_skcm_entry.py'):
        raise RuntimeError('SKCM publication code changed since submission')
    subprocess.run([core.config()['python'], '-B', str(worker), '--run-id', core.ROOT.name], check=True)
    core.atomic_json(core.ROOT / 'provenance/release.json', {
        'status': 'complete', 'design': skcm_design.DESIGN, 'code_identity': core.code_identity(),
        'collection': core.record(receipt), 'active_publication': core.record(publication),
        'counts': core.read_json(receipt)['counts'],
    })
