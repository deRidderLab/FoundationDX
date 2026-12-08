"""Assemble current survival tables from the verified source releases."""

from html import escape
import os
from pathlib import Path

import numpy as np
import pandas as pd

import coxnet_publication
import lodo_layout
import random_projection_publication
import release
import skcm_publication


VIEWS = {
    'tcga': ('tcga',),
    'breast': ('breast', 'breast/combat_transductive'),
    'colon': ('colon', 'colon/combat_transductive'),
    'melanoma_lodo': ('melanoma_lodo',),
    'soft_tissue_sarcoma_lodo': ('soft_tissue_sarcoma_lodo',),
    'melanoma_oneModel': ('melanoma_oneModel',),
    'soft_tissue_sarcoma_oneModel': ('soft_tissue_sarcoma_oneModel',),
}
EXPECTED = dict(zip(VIEWS, [(225, 86949, 1125), (46, 116810, 46), (98, 29060, 98),
                           (384, 46560, 384), (336, 42240, 336), (140, 10340, 140), (120, 12480, 120)]))
COUNTS = {'metric_cells': 1349, 'predictions': 344439, 'fit_references': 2249, 'fits': 1829}
RETIRED = {'raw_glmnet_cox_alpha001', 'raw_glmnet_cox_bic_alpha05', 'historical_glmnet_cox_alpha001',
           'historical_glmnet_cox_bic_alpha05', 'skcm_glmnet_cox_alpha001', 'skcm_glmnet_cox_bic_alpha05'}
COXNET = 'raw_coxnet_fixed'
PROJECTION = 'random_projection_bilinear'
KEY = ['view', 'task', 'branch', 'cohort', 'model', 'route', 'correction']
FIT_KEY = [*KEY, 'fold']
SCORE_KEY = [*FIT_KEY, 'sample_id']
SOURCE_FIT = ['source_job_id', 'source_job_identity', 'head_sha256', 'source_completion_sha256']
TCGA_FOLD_TABLES = ('tcga_cindex_by_fold.csv', 'tcga_fold_standardization.csv')


def read_table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_table(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format='%.17g', compression={'method': 'gzip', 'mtime': 0}
                 if path.suffix == '.gz' else None)


class Sources:
    def __init__(self, root):
        self.paths = release.Paths(root)
        self.checker = release.Checker(self.paths)
        self.used = {}
        original, base, documents = lodo_layout.read_base(self.paths)
        self.original = original
        layout = release.read_json(root / lodo_layout.LAYOUT)
        if layout['status'] != 'complete' or layout['base_documents'] != documents:
            raise RuntimeError('Missing the verified LODO layout')
        projected, attestation = lodo_layout.project_release(root.name, original, base, layout['replacements'])
        skcm = release.read_json(root / skcm_publication.RECEIPT)
        projected, _ = skcm_publication.project(self.paths, projected, attestation, skcm, self.checker)
        records = [*projected['publication_files'], *(item['active'] for item in layout['replacements']),
                   *skcm['active_files']]
        self.tables = {item['path']: item for item in records}
        for item in documents:
            self.load(item)
        for path in (lodo_layout.LAYOUT, skcm_publication.RECEIPT):
            self.load(self.paths.record(root / path))
        for view, folders in VIEWS.items():
            for rel in folders:
                if not (view.endswith('_oneModel') or rel.endswith('/combat_transductive')):
                    continue
                path = root / rel / 'publication.json'
                self.load(self.paths.record(path))
                published = release.read_json(path)
                self.load(published['collection'])
                for item in published['files']:
                    name = self.paths.logical(root / rel / item['path'])
                    self.tables[name] = {**item, 'path': name}
        for name, publisher in (('coxnet_fixed', coxnet_publication), ('random_projection', random_projection_publication)):
            pointer = publisher.active(root, verify=True)
            if pointer is None:
                raise RuntimeError(f'Missing verified {name} source')
            self.load(self.paths.record(root / publisher.ACTIVE))
            source = root / pointer['publication']['path']
            self.load({**pointer['publication'], 'path': self.paths.logical(source)})
            for item in release.read_json(source)['files']:
                path = self.paths.logical(source.parent / item['path'])
                self.tables[path] = {**item, 'path': path}

    def load(self, item):
        key = (item['path'], item['sha256'])
        path = self.checker.record(item, direct=True, force=True)
        self.used[key] = {k: item[k] for k in ('path', 'sha256', 'bytes')}
        return path

    def table(self, relative):
        path = self.paths.logical(self.paths.root / relative)
        return read_table(self.load(self.tables[path]))


def retained(table):
    return table.loc[~table.model.isin(RETIRED)].copy()


def cohort_directory(view, cohort):
    slug = cohort.removeprefix('TCGA_') if view == 'tcga' else cohort
    if slug in ('', '.', '..') or Path(slug).name != slug:
        raise ValueError(f'Unsafe cohort name: {cohort}')
    return Path('outputs', 'by_cancer' if view == 'tcga' else 'by_cohort', slug)


def supplemental_index(source, view, relative, subject, model):
    folder = 'coxnet_fixed' if model == COXNET else 'random_projection'
    records = source.table(Path('reports', folder, view) / relative / 'fit_index.csv')
    fields = ['source_job_id', 'source_job_identity', 'correction', 'head_sha256', 'source_completion_sha256']
    keys = ['source_job_id', 'source_job_identity', 'correction']
    preds = subject.loc[subject.model.eq(model), [*FIT_KEY, 'endpoint', 'time_unit', 'family', 'state', 'head', *SOURCE_FIT]].drop_duplicates()
    if model == PROJECTION:
        records['fold'] = '0'
        records['model'] = model
    keys.append('fold')
    selected = preds.merge(records.drop(columns=['model', 'view', 'task', 'branch']), on=keys,
                          validate='one_to_one', suffixes=('', '_fit'), how='outer', indicator=True)
    if (not selected['_merge'].eq('both').all()
            or any(not selected[field].eq(selected[f'{field}_fit']).all()
                   for field in fields if field not in keys)):
        raise RuntimeError(f'Supplemental fit indexes do not identify the saved risks: {view}/{relative}/{model}')
    selected = selected.drop(columns=['_merge', 'head_sha256_fit', 'source_completion_sha256_fit'])
    selected['fit_directory'] = source.paths.root.name + '/' + selected.fit_directory
    selected['prediction_file'] = selected.fit_directory + '/predictions.csv'
    selected['job_directory'] = (selected.fit_directory if model == COXNET
                                 else selected.fit_directory.map(lambda name: str(Path(name).parents[1])))
    selected['artifact_kind'] = 'fitted_head'
    selected['new_fit'] = 'True'
    return selected.fillna('')


def verify_fit_paths(paths, index, *, full=False):
    checker = release.Checker(paths, full=full)
    for row in index.drop_duplicates(['fit_directory', 'prediction_file']).itertuples(index=False):
        fit = paths.safe(paths.package / row.fit_directory)
        job = paths.safe(paths.package / row.job_directory)
        pred = paths.safe(paths.package / row.prediction_file)
        head = fit / ('head.npz' if row.model == COXNET else 'head.pt')
        marker = job / 'complete.json'
        if (not head.is_file() or not pred.is_file() or not marker.is_file()
                or not fit.is_relative_to(job) or not pred.is_relative_to(job)):
            raise RuntimeError(f'Missing active fit or scoring artifact: {fit}')
        checker.record({'path': paths.logical(marker), 'bytes': marker.stat().st_size,
                        'sha256': row.source_completion_sha256}, direct=True, force=True)
        if full:
            checker.record({'path': paths.logical(head), 'bytes': head.stat().st_size,
                            'sha256': row.head_sha256}, direct=True, force=True)
        for score_file in getattr(row, 'prediction_files', row.prediction_file).split(';'):
            scoring = paths.safe(paths.package / score_file)
            if not scoring.is_relative_to(job) or not scoring.is_file():
                raise RuntimeError(f'Missing scoring route in active fit coverage: {scoring}')
        if getattr(row, 'scaler', '') and not paths.safe(paths.package / row.scaler).is_file():
            raise RuntimeError(f'Missing projection scaler: {row.scaler}')


def combine(source, view):
    root = Path('reports/coxnet_fixed', view, 'results')
    metrics, predictions = (retained(source.table(root / name)).assign(view=view)
                            for name in ('metrics.csv', 'predictions.csv.gz'))
    if view != 'tcga':
        rp = Path('reports/random_projection', view, 'results')
        metrics = pd.concat([metrics, source.table(rp / 'metrics.csv')], ignore_index=True)
        predictions = pd.concat([predictions, source.table(rp / 'predictions.csv.gz')], ignore_index=True)
    metrics, predictions = metrics.fillna(''), predictions.fillna('')

    groups = predictions.groupby(FIT_KEY, sort=False)
    observed = groups.agg(cohort_prediction_n=('sample_id', 'size'),
                          cohort_events=('event', lambda rows: sum(map(int, rows)))).reset_index()
    values = predictions[[*FIT_KEY, *SOURCE_FIT]].drop_duplicates()
    if (metrics.duplicated(KEY).any() or predictions.duplicated(SCORE_KEY).any()
            or values.duplicated(FIT_KEY).any() or not np.isfinite(predictions.risk.astype(float)).all()
            or set(map(tuple, metrics[KEY].to_numpy())) != set(map(tuple, observed[KEY].to_numpy()))):
        raise RuntimeError(f'Duplicate or incomplete retained rows in {view}')
    indexes = []
    for cohort, patient_rows in predictions.groupby('cohort', sort=True):
        rel = cohort_directory(view, cohort)
        originals = [retained(source.table(Path(folder) / rel / 'fit_index.csv')).assign(view=view)
                     for folder in VIEWS[view]]
        indexes.extend(originals)
        indexes.append(supplemental_index(source, view, rel, patient_rows, COXNET))
        if view != 'tcga':
            indexes.append(supplemental_index(source, view, rel, patient_rows, PROJECTION))
    index = pd.concat(indexes, ignore_index=True).fillna('')
    index = index.drop(columns=['cohort_prediction_n', 'cohort_events']).merge(observed, on=FIT_KEY,
                        how='outer', validate='one_to_one', indicator=True)
    if (not index['_merge'].eq('both').all()
            or len(index.merge(values, on=[*FIT_KEY, *SOURCE_FIT], validate='one_to_one')) != len(index)):
        raise RuntimeError(f'Fit references differ from the exact saved prediction groups: {view}')
    index = index.drop(columns='_merge').fillna('')
    shared = index.groupby('fit_directory').cohort.agg(lambda src: ';'.join(sorted(set(src))))
    scored = index.groupby(['fit_directory', 'route']).cohort.agg(lambda src: ';'.join(sorted(set(src))))
    index['shared_fit_cohorts'] = index.fit_directory.map(shared)
    index['evaluated_cohorts_for_route'] = [scored.loc[row.fit_directory, row.route] for row in index.itertuples()]
    actual = (len(metrics), len(predictions), len(index))
    if actual != EXPECTED[view]:
        raise RuntimeError(f'Current table coverage differs in {view}: {actual}')
    return metrics, predictions, index


def fit_coverage(index):
    cols = ['route', 'fit_directory', 'cohort', 'fold']
    grouped = index.sort_values(cols).groupby('fit_directory', sort=True)
    result = grouped.head(1).copy()
    result['routes'] = result.fit_directory.map(grouped.route.agg(lambda rows: ';'.join(sorted(set(rows)))))
    result['prediction_files'] = result.fit_directory.map(grouped.prediction_file.agg(lambda rows: ';'.join(sorted(set(rows)))))
    return result.drop(columns=['cohort', 'cohort_prediction_n', 'cohort_events', 'browse_link', 'evaluated_cohorts_for_route'])


def cohort_means(metrics):
    means = []
    for (view, arm), rows in metrics.groupby(['view', 'correction'], sort=True):
        for route in sorted(rows.loc[rows.family.eq('m1000'), 'route'].unique()):
            permitted = rows.route.isin([route, 'native_source_coordinate'])
            if route != 'direct':
                permitted &= rows.model.ne(PROJECTION)
            chosen = rows.loc[permitted].copy()
            chosen = chosen.loc[chosen.cohort.isin(chosen.loc[chosen.family.eq('m1000'), 'cohort'])]
            for metric in ('cindex', 'estimate'):
                chosen[metric] = pd.to_numeric(chosen[metric], errors='coerce')
                wide = chosen.pivot(index='cohort', columns='model', values=metric)
                complete = wide.dropna()
                for model, value in complete.mean().items():
                    means.append({'view': view, 'task': rows.task.iloc[0], 'branch': rows.branch.iloc[0],
                                  'correction': arm, 'm1000_route': route, 'model': model, 'metric': metric,
                                  'equal_cohort_mean': value, 'jointly_evaluable_cohorts': len(complete),
                                  'total_cohorts': len(wide)})
    return pd.DataFrame(means)


def view_page(stage, paths, directory, cohort, metrics, predictions, fit_index):
    target = stage / directory
    index = fit_index.copy()
    index['browse_link'] = [os.path.relpath(paths.package / name, paths.root / directory)
                            for name in index.fit_directory]
    for frame, name in ((metrics, 'metrics.csv'), (predictions, 'predictions.csv.gz'), (index, 'fit_index.csv')):
        write_table(frame, target / name)
    page = [f'<h2>{escape(cohort)}</h2>', '<p><a href="metrics.csv">Metrics</a> · '
            '<a href="predictions.csv.gz">Predictions</a> · <a href="fit_index.csv">Fit index</a></p>', '<ul>']
    for row in index.itertuples(index=False):
        label = f'{row.model} · {row.route} · {row.correction}'
        if row.fold != '0':
            label += f' · Fold {row.fold}'
        page.append(f'<li><a href="{escape(row.browse_link, quote=True)}/">{escape(label)}</a></li>')
    (target / 'index.html').write_text('\n'.join([*page, '</ul>', '']))
