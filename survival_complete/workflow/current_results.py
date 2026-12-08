"""Assemble and verify the seven survival benchmark views used in the paper."""

import csv
import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd

import current_tables as tables
import release


SCHEMA = 'm1000_current_survival_results_v2'
ACTIVE = Path('provenance/current_results.json')
ROOT = Path(__file__).resolve().parents[1]
SKCM_AUDIT = Path('runs/tcga-skcm-primary-metastatic/tcga/prepared/SKCM/cohort_audit.json')
AGGREGATES = ('metrics.csv', 'fit_coverage.csv', 'equal_cohort_means.csv', *tables.TCGA_FOLD_TABLES)


def artifact_paths(metrics):
    """Enumerate the scientific tables for these views, including separately restored readouts."""
    output = {SKCM_AUDIT, *(Path('reports') / name for name in (*AGGREGATES, 'predictions.csv.gz'))}
    for view, folders in tables.VIEWS.items():
        subset = metrics.loc[metrics.view.eq(view)]
        for folder in folders:
            branch = Path(folder)
            results = branch / 'results'
            output.update(results / name for name in ('metrics.csv', 'fit_coverage.csv', 'predictions.csv.gz'))
            if view == 'tcga':
                output.update(results / name for name in ('equal_cohort_means.csv', *tables.TCGA_FOLD_TABLES))
            if branch.name == 'combat_transductive' or view.endswith('_oneModel'):
                output.add(results / 'paired_metrics.csv')
            rows = subset.loc[subset.correction.eq('combat_transductive')] if branch.name == 'combat_transductive' else subset
            for cohort in rows.cohort.unique():
                directory = branch / tables.cohort_directory(view, cohort)
                output.update(directory / name for name in ('metrics.csv', 'fit_index.csv', 'predictions.csv.gz'))
    return sorted(output)


def build_receipt(root):
    """Recreate the release receipt from hydrated study results without historical manifests."""
    paths = release.Paths(root)
    metrics = tables.read_table(root / 'reports/metrics.csv')
    files = [paths.record(root / name) for name in artifact_paths(metrics)]
    return {'schema': SCHEMA, 'status': 'complete', 'counts': tables.COUNTS, 'files': files}


def verify_rows(view, metrics, predictions):
    fields = ['view', 'task', 'branch', 'cohort', 'correction', 'fold', 'sample_id']
    columns = ['patient_id', 'endpoint', 'time_unit', 'event', 'time']
    reference = predictions.loc[predictions.model.eq('m1000_step558000_bilinear') & predictions.route.eq('direct'),
                                [*fields, *columns]]
    aligned = predictions.merge(reference, on=fields, validate='many_to_one', how='left', suffixes=('', '_ref'))
    if (len(aligned) != len(predictions) or any(not aligned[k].eq(aligned[f'{k}_ref']).all() for k in columns[:-1])
            or not np.allclose(aligned.time.astype(float), aligned.time_ref.astype(float), rtol=0, atol=1e-12)):
        raise RuntimeError(f'Saved patient, outcome or fold identities differ in {view}')
    counted = predictions.groupby(tables.KEY, sort=False).agg(n=('sample_id', 'size'),
                     events=('event', lambda items: sum(map(int, items)))).reset_index()
    support = metrics.merge(counted, on=tables.KEY, how='outer', validate='one_to_one')
    if not (support.n.eq(support.n_patients.astype(int)).all() and support.events.eq(support.n_events.astype(int)).all()):
        raise RuntimeError(f'Saved prediction counts or event totals differ in {view}')


def paired_metrics(metrics, index):
    keys = [key for key in tables.KEY if key != 'correction']
    outcomes = ['endpoint', 'time_unit', 'policy', 'horizon', 'n_patients', 'n_events', 'n_cases', 'n_future_controls']
    provenance = ['source_run', 'source_job_id', 'source_completion_sha256']
    columns = ['cindex', 'td_auc', 'status', *provenance]
    metrics = metrics.merge(index[[*tables.KEY, *provenance]], on=tables.KEY, validate='one_to_one')
    metrics = metrics.rename(columns={'estimate': 'td_auc'})
    plain = metrics.loc[metrics.correction.eq('none'), [*keys, *outcomes, *columns]]
    combat = metrics.loc[metrics.correction.eq('combat_transductive'), [*keys, *outcomes, *columns]]
    pairs = plain.merge(combat, on=keys, validate='one_to_one', suffixes=('_none', '_combat_transductive'))
    for column in outcomes:
        a, b = (pairs[f'{column}_{arm}'] for arm in ('none', 'combat_transductive'))
        if column == 'horizon':
            np.testing.assert_allclose(pd.to_numeric(a, errors='coerce'), pd.to_numeric(b, errors='coerce'),
                                       rtol=0, atol=1e-10, equal_nan=True)
        elif not a.eq(b).all():
            raise RuntimeError(f'Paired metric support differs for {column}')
        pairs[column] = a
    for column in ('cindex', 'td_auc'):
        pairs[f'delta_{column}'] = (pd.to_numeric(pairs[f'{column}_combat_transductive'], errors='coerce')
                                    - pd.to_numeric(pairs[f'{column}_none'], errors='coerce'))
    cols = [*keys, *outcomes, *[f'{col}_{arm}' for arm in ('none', 'combat_transductive') for col in columns],
            'delta_cindex', 'delta_td_auc']
    return pairs[cols]


def write_view(source, stage, view, metrics, predictions, index):
    selected = [('metrics.csv', metrics), ('predictions.csv.gz', predictions), ('fit_coverage.csv', tables.fit_coverage(index))]
    folders = tables.VIEWS[view]
    linked_pairs = view not in ('tcga', 'melanoma_lodo', 'soft_tissue_sarcoma_lodo')
    for folder in folders:
        branch = Path(folder)
        arm = (('combat_transductive' if branch.name == 'combat_transductive' else 'none')
               if len(folders) == 2 else None)
        for name, data in selected:
            subset = data.loc[data.correction.eq(arm)] if arm is not None else data
            tables.write_table(subset, stage / branch / 'results' / name)
        if linked_pairs and (len(folders) == 1 or arm == 'combat_transductive'):
            tables.write_table(paired_metrics(metrics, index), stage / branch / 'results/paired_metrics.csv')
        # The primary browse covers both arms even where the figure input
        # tables use separate breast and colon directories per arm.
        for cohort, rows in predictions.groupby('cohort', sort=True):
            if branch.name == 'combat_transductive':
                rows = rows.loc[rows.correction.eq(arm)]
            if rows.empty:
                continue
            rel = branch / tables.cohort_directory(view, cohort)
            m = metrics.loc[metrics.cohort.eq(cohort) & metrics.correction.isin(rows.correction)]
            i = index.loc[index.cohort.eq(cohort) & index.correction.isin(rows.correction)]
            tables.view_page(stage, source.paths, rel, cohort, m, rows, i)


def tables_for(source, stage=None):
    sets = []
    for view in tables.VIEWS:
        metrics, predictions, index = tables.combine(source, view)
        verify_rows(view, metrics, predictions)
        if stage is not None:
            write_view(source, stage, view, metrics, predictions, index)
        sets.append((metrics, predictions, index))
        print(f'Checked {view}: {len(metrics)} metrics, {len(predictions)} predictions, {len(index)} fit links', flush=True)
    metrics, predictions, index = (pd.concat(parts, ignore_index=True).fillna('') for parts in zip(*sets))
    coverage = tables.fit_coverage(index)
    count = dict(zip(tables.COUNTS, (len(metrics), len(predictions), len(index), len(coverage))))
    if count != tables.COUNTS or set(metrics.model) & tables.RETIRED:
        raise RuntimeError(f'Unexpected benchmark coverage: {count}')
    tables.verify_fit_paths(source.paths, index)
    if stage is None:
        return count
    means = tables.cohort_means(metrics)
    for name, data in (('metrics.csv', metrics), ('predictions.csv.gz', predictions), ('fit_coverage.csv', coverage),
                       ('equal_cohort_means.csv', means)):
        tables.write_table(data, stage / 'reports' / name)
    tables.write_table(means.loc[means.view.eq('tcga')], stage / 'tcga/results/equal_cohort_means.csv')
    for name in tables.TCGA_FOLD_TABLES:
        data = tables.retained(source.table(Path('reports/coxnet_fixed/tcga/results') / name))
        if len(data) != 1125 or data.duplicated(['cohort', 'model', 'fold']).any():
            raise RuntimeError(f'Incomplete TCGA fold table: {name}')
        for folder in ('reports', 'tcga/results'):
            tables.write_table(data, stage / folder / name)
    return count


def inspect(root=ROOT):
    path = root / ACTIVE
    if not path.is_file():
        return None
    value = release.read_json(path)
    if value['schema'] != SCHEMA or value['status'] != 'complete' or value['counts'] != tables.COUNTS:
        raise RuntimeError('Invalid current survival release receipt')
    return value


def verify_prediction_file(path, metrics):
    """Compare every saved score to the held-out outcome of the reference model in bounded memory."""
    reference = {}
    def subject(row):
        return tuple(row[name] for name in ('view', 'task', 'branch', 'cohort', 'correction', 'fold', 'sample_id'))
    with gzip.open(path, 'rt', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['model'] == 'm1000_step558000_bilinear' and row['route'] == 'direct':
                key = subject(row)
                if key in reference:
                    raise ValueError('Duplicate held-out case in the direct, epoch-775 reference')
                reference[key] = (len(reference), row['patient_id'], row['endpoint'], row['time_unit'],
                                  int(row['event']), float(row['time']))
    expected = {tuple(row[name] for name in tables.KEY): (int(row['n_patients']), int(row['n_events']))
                for row in metrics.to_dict('records')}
    seen = {key: set() for key in expected}
    events = dict.fromkeys(expected, 0)
    with gzip.open(path, 'rt', newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in tables.KEY)
            index, patient, endpoint, unit, event, time = reference[subject(row)]
            if (index in seen[key] or (patient, endpoint, unit, event) !=
                    (row['patient_id'], row['endpoint'], row['time_unit'], int(row['event']))
                    or not math.isclose(time, float(row['time']), rel_tol=0, abs_tol=1e-12)
                    or not math.isfinite(float(row['risk']))):
                raise ValueError(f'Patient identity, held-out outcome or risk differs for {key}')
            seen[key].add(index)
            events[key] += event
    counts = {key: (len(seen[key]), events[key]) for key in expected}
    if counts != expected:
        raise ValueError('Held-out prediction and event counts differ from the metric tables')
    return sum(count for count, events in counts.values())


def verify_current(root, value, *, full=False):
    """Verify the published aggregates and optionally the current patient-level results and fits."""
    paths = release.Paths(root)
    checker = release.Checker(paths)
    records = {item['path']: item for item in value['files']}
    if len(records) != len(value['files']):
        raise RuntimeError('Duplicate published artifact records')
    for name in AGGREGATES:
        checker.record(records[f'{root.name}/reports/{name}'], direct=True, force=True)
    metrics = tables.read_table(root / 'reports/metrics.csv')
    expected_paths = {str(Path(root.name) / name) for name in artifact_paths(metrics)}
    if set(records) != expected_paths:
        raise RuntimeError('The receipt does not match the seven published study layouts')
    fits = tables.read_table(root / 'reports/fit_coverage.csv')
    if metrics.duplicated(tables.KEY).any() or fits.fit_directory.duplicated().any():
        raise RuntimeError('Duplicate metric or fitted model in the current tables')
    views = set(tables.VIEWS)
    if (set(metrics.view) != views or len(fits) != tables.COUNTS['fits']
            or set(metrics.loc[metrics.family.eq('penalized_cox'), 'model']) != {tables.COXNET}
            or set(metrics.loc[metrics.model.eq(tables.COXNET), 'view']) != views
            or set(metrics.loc[metrics.model.eq(tables.PROJECTION), 'view']) != views - {'tcga'}
            or metrics.model.isin(tables.RETIRED).any()):
        raise RuntimeError('The current model, fit or view coverage has changed')
    for view, (cells, scores, _) in tables.EXPECTED.items():
        subset = metrics.loc[metrics.view.eq(view)]
        if (len(subset), subset.n_patients.astype(int).sum()) != (cells, scores):
            raise RuntimeError(f'Metric coverage or prediction support changed for {view}')
    tcga = metrics[metrics.view.eq('tcga')]
    skcm = tcga[tcga.cohort.eq('TCGA_SKCM')]
    if (tcga.cohort.nunique() != 25 or skcm.empty
            or set(zip(skcm.n_patients, skcm.n_events)) != {('454', '322')}):
        raise RuntimeError('Expected the expanded primary and metastatic SKCM PFS results')
    keys = ['cohort', 'model', 'fold']
    fold_counts, scales = (tables.read_table(root / 'reports' / name) for name in tables.TCGA_FOLD_TABLES)
    expected_folds = {(cohort, model, str(fold)) for cohort, model in
                      tcga[['cohort', 'model']].itertuples(index=False) for fold in range(1, 6)}
    for frame in (fold_counts, scales):
        if frame.duplicated(keys).any() or set(frame[keys].itertuples(index=False, name=None)) != expected_folds:
            raise RuntimeError('Invalid TCGA cancer, model or five-fold coverage')
    compared = fold_counts.merge(scales, on=keys, validate='one_to_one')
    if not compared.n_patients.eq(compared.n).all():
        raise RuntimeError('TCGA concordance and standardization fold sizes differ')
    group_sizes = fold_counts.assign(n=fold_counts.n_patients.astype(int)).groupby(['cohort', 'model']).n.sum()
    if not group_sizes.equals(tcga.set_index(['cohort', 'model']).n_patients.astype(int).sort_index()):
        raise RuntimeError('TCGA fold sizes disagree with published cohort support')
    observed = tables.cohort_means(metrics)
    expected = pd.read_csv(root / 'reports/equal_cohort_means.csv')
    pd.testing.assert_frame_equal(observed, expected, check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
    summary = {'status': 'verified', 'scope': 'current_aggregates', 'views': len(views),
               'metric_cells': len(metrics), 'fits': len(fits),
               'prediction_support': int(metrics.n_patients.astype(int).sum()),
               'tcga_cancers': tcga.cohort.nunique(), 'skcm_patients': 454, 'skcm_events': 322}
    if full:
        if not (root / 'reports/predictions.csv.gz').is_file():
            raise FileNotFoundError('Restore the current patient predictions and fit artifacts before using --full')
        summary.update(verify_readouts(root, value, full=True))
        summary['verified_prediction_rows'] = verify_prediction_file(root / 'reports/predictions.csv.gz', metrics)
        by_specimen = release.read_json(root / SKCM_AUDIT)['by_specimen']
        if by_specimen != {'tcga_skcm_primary': {'patients': 103, 'events': 44},
                           'tcga_skcm_metastatic': {'patients': 351, 'events': 278}}:
            raise RuntimeError('The expanded SKCM specimen counts differ from the producing run')
        summary['skcm_specimens'] = by_specimen
        summary['scope'] = 'current_hydrated'
    return summary


def verify_readouts(root, value, *, full):
    paths = release.Paths(root)
    checker = release.Checker(paths)
    names = {item['path'] for item in value['files']}
    if len(names) != len(value['files']):
        raise RuntimeError('Duplicate current readout records')
    for item in value['files']:
        checker.record(item, direct=True, force=True)
    metrics = tables.read_table(root / 'reports/metrics.csv')
    coverage = tables.read_table(root / 'reports/fit_coverage.csv')
    if (len(metrics) != tables.COUNTS['metric_cells'] or len(coverage) != tables.COUNTS['fits']
            or metrics.duplicated(tables.KEY).any() or coverage.fit_directory.duplicated().any()
            or metrics.model.isin(tables.RETIRED).any()):
        raise RuntimeError('Current aggregate tables do not match their release')
    tables.verify_fit_paths(paths, coverage, full=full)
    return dict(value['counts'])
