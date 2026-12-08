"""Verify matched controls and publish the sealed TCGA-trained cohort views."""
import fcntl
from html import escape
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from common import core


DESTINATIONS = {
    'melanoma': 'melanoma_oneModel',
    'soft_tissue_sarcoma': 'soft_tissue_sarcoma_oneModel',
    'breast': 'breast/combat_transductive',
    'colon': 'colon/combat_transductive',
}
CONTROL_TASKS = ('breast', 'colon')
PAIR_KEYS = ['task', 'cohort', 'model', 'route']
OUTCOMES = ['endpoint', 'time_unit', 'patient_id', 'time', 'event']
PROVENANCE = ['source_run', 'source_job_id', 'source_completion_sha256']


def read_controls():
    design = core.read_json(core.ROOT / 'config/tcga_external.json')
    source = core.local(core.SHARED / 'provenance/release.json')
    base = core.record(source)
    release = core.read_json(source)
    if base['sha256'] != design['base_release_sha256'] or release.get('status') != 'complete':
        raise RuntimeError('The authenticated uncorrected benchmark release changed')

    inventory = {item['path']: item for item in release['files']}
    metrics, predictions, artifacts = [], [], []
    for task in CONTROL_TASKS:
        for name, tables in [('metrics.csv', metrics), ('predictions.csv.gz', predictions)]:
            path = core.SHARED / task / 'results' / name
            key = str(path.relative_to(core.PACKAGE))
            if key not in inventory:
                raise RuntimeError(f'Missing sealed uncorrected source: {key}')
            item = inventory[key]
            frame = pd.read_csv(core.check_record(item), dtype={'sample_id': str, 'patient_id': str},
                                float_precision='round_trip')
            selected = frame.loc[frame.task.eq(task) & frame.branch.eq('external') & frame.correction.eq('none')
                                 & frame.route.isin(['direct', 'native_source_coordinate'])]
            if selected.empty:
                raise RuntimeError(f'Missing uncorrected control cells: {key}')
            tables.append(selected)
            artifacts.append(item)
    return pd.concat(metrics, ignore_index=True), pd.concat(predictions, ignore_index=True), {
        'base_release': base, 'files': artifacts,
    }


def compare_arms(uncorrected, corrected, raw_predictions, corrected_predictions):
    """Match risks on explicit identity and outcome keys before comparing metrics."""
    keys = [*PAIR_KEYS, 'sample_id']
    for frame in (raw_predictions, corrected_predictions):
        if (frame.duplicated(keys).any() or frame.duplicated([*PAIR_KEYS, 'patient_id']).any()
                or not np.isfinite(frame.risk).all() or not frame.fold.eq(0).all()):
            raise RuntimeError('Invalid patient or risk identities in a paired transfer arm')
    raw_outcomes = raw_predictions.set_index(keys)[OUTCOMES].sort_index()
    corrected_outcomes = corrected_predictions.set_index(keys)[OUTCOMES].sort_index()
    pd.testing.assert_frame_equal(raw_outcomes, corrected_outcomes, check_dtype=False,
                                  check_exact=False, atol=1e-12, rtol=0)

    population = corrected_predictions.groupby(PAIR_KEYS).agg(
        n_patients=('sample_id', 'size'), n_events=('event', 'sum')).sort_index()
    contract = ['endpoint', 'time_unit', 'policy', 'horizon', 'n_patients', 'n_events',
                'n_cases', 'n_future_controls']
    uncorrected = uncorrected.set_index(PAIR_KEYS, verify_integrity=True).sort_index()
    corrected = corrected.set_index(PAIR_KEYS, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(uncorrected[contract], corrected[contract], check_dtype=False,
                                  check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(corrected[['n_patients', 'n_events']], population, check_dtype=False)

    output = corrected[contract].copy()
    for label, metrics, predictions in (('none', uncorrected, raw_predictions),
                                         ('combat_transductive', corrected, corrected_predictions)):
        estimates = metrics[['cindex', 'estimate', 'status']].rename(columns={'estimate': 'td_auc'})
        identity = predictions[PAIR_KEYS + PROVENANCE].drop_duplicates().set_index(PAIR_KEYS, verify_integrity=True)
        output = output.join(estimates.join(identity).add_suffix('_' + label))
    output['delta_cindex'] = output.cindex_combat_transductive - output.cindex_none
    output['delta_td_auc'] = output.td_auc_combat_transductive - output.td_auc_none
    output['uncorrected_source'] = np.where(output.index.get_level_values('task').isin(CONTROL_TASKS),
                                            'sealed_benchmark_release', 'same_transfer_run')
    return output.reset_index()


def transfer_pairs(metrics, predictions):
    control_metrics, control_predictions, controls = read_controls()
    uncorrected = pd.concat([metrics.loc[metrics.correction.eq('none')], control_metrics], ignore_index=True)
    raw_predictions = pd.concat([predictions.loc[predictions.correction.eq('none')], control_predictions],
                                ignore_index=True)
    paired = compare_arms(uncorrected, metrics.loc[metrics.correction.eq('combat_transductive')],
                          raw_predictions, predictions.loc[predictions.correction.eq('combat_transductive')])
    return paired, controls


def write_cohort_views(stage, destination, jobs, fits, metrics, predictions):
    from build_browse import INDEX_FIELDS, _component, _method

    output = stage / 'outputs/by_cohort'
    lookup = fits.set_index(['job_id', 'head'], verify_integrity=True)
    links = {}
    for cohort, scored in predictions.groupby('cohort', sort=True):
        relative = Path('outputs/by_cohort') / _component(cohort, 'cohort')
        view = stage / relative
        view.mkdir(parents=True)
        scored.sort_values([*PAIR_KEYS, 'correction', 'sample_id']).to_csv(
            view / 'predictions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
        metrics.loc[metrics.cohort.eq(cohort)].sort_values([*PAIR_KEYS, 'correction']).to_csv(
            view / 'metrics.csv', index=False)
        index = []
        for (job_id, head), subset in scored.groupby(['source_job_id', 'head'], sort=True):
            job = jobs[job_id]
            fit = lookup.loc[(job_id, head), :]
            job_dir = core.local(core.output_directory(job))
            fit_dir = core.local(job_dir / 'fits' / head)
            marker = job_dir / 'complete.json'
            if (str(fit_dir.relative_to(core.PACKAGE)) != fit.fit_directory
                    or not (fit_dir / 'predictions.csv').is_file()
                    or core.sha256(marker) != fit.source_completion_sha256):
                raise RuntimeError(f'Cannot link an unauthenticated transfer fit: {job_id}/{head}')
            alias = Path('models') / job['correction'] / job['route'] / _method(job)
            link = relative / alias
            target = os.path.relpath(job_dir, (destination / link).parent)
            entry = {'path': str(link), 'target': target, 'completion': core.record(marker)}
            if link not in links:
                (stage / link).parent.mkdir(parents=True, exist_ok=True)
                (stage / link).symlink_to(target, target_is_directory=True)
                links[link] = entry
            elif links[link] != entry:
                raise RuntimeError(f'Conflicting model link: {link}')
            first = subset.iloc[0].to_dict()
            index.append({
                **{column: first[column] for column in INDEX_FIELDS if column in first},
                'job_id': job_id, 'heldout_group': '', 'training_dataset': job['training_dataset'],
                'fit_directory': fit.fit_directory, 'job_directory': str(job_dir.relative_to(core.PACKAGE)),
                'prediction_file': str((fit_dir / 'predictions.csv').relative_to(core.PACKAGE)),
                'browse_link': str(alias), 'shared_fit_cohorts': json.dumps(sorted(job['external_datasets'])),
                'evaluated_cohorts_for_route': json.dumps(sorted(job['external_datasets'])),
                'cohort_prediction_n': len(subset), 'cohort_events': int(subset.event.sum()),
                'training_n': int(fit.training_n), 'training_events': int(fit.training_events),
                'test_n': int(fit.test_n), 'new_fit': True, 'artifact_kind': 'saved_fit',
            })
        pd.DataFrame(index, columns=INDEX_FIELDS).to_csv(view / 'fit_index.csv', index=False)
    if not output.is_dir():
        raise RuntimeError('Cannot publish a task with zero external cohorts')
    return [links[key] for key in sorted(links)]


def write_index(task, stage, metrics):
    title = task.replace('_', ' ').title() + ' TCGA-trained survival'
    gallery = [
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{escape(title)}</title><h1>{escape(title)}</h1>',
        '<p>TCGA outcomes were used for fitting. The pooled ComBat arm is transductive and uses external expression.</p>',
        '<p><a href="results/metrics.csv">Metrics</a> · <a href="results/paired_metrics.csv">Paired metrics</a> · '
        '<a href="results/predictions.csv.gz">Predictions</a></p>',
        '<ul>',
    ]
    gallery.extend(f'<li><a href="outputs/by_cohort/{escape(cohort)}/">{escape(cohort)}</a></li>'
                   for cohort in sorted(metrics.cohort.unique()))
    gallery.append('</ul>')
    for plot in sorted((stage / 'plots').glob('*.png')):
        relative = str(plot.relative_to(stage))
        gallery.append(f'<p><a href="{escape(str(Path(relative).with_suffix(".pdf")))}">'
                       f'<img style="max-width:100%" src="{escape(relative)}" alt="{escape(plot.stem)}"></a></p>')
    (stage / 'index.html').write_text('\n'.join(gallery) + '\n')


def verify_tree(root, destination, receipt):
    record_path = core.local(root / 'publication.json')
    if core.read_json(record_path) != receipt:
        raise RuntimeError(f'Conflicting transfer publication: {root}')
    files = {item['path']: item for item in receipt['files']}
    links = {item['path']: item for item in receipt['links']}
    material = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_symlink() or path.is_file()}
    if material != set(files) | set(links) | {'publication.json'}:
        raise RuntimeError(f'Transfer publication inventory differs: {root}')
    for name, item in files.items():
        path = core.local(root / name)
        if path.stat().st_size != item['bytes'] or core.sha256(path) != item['sha256']:
            raise RuntimeError(f'Transfer publication content changed: {path}')
    for name, item in links.items():
        path = root / name
        core.local(path.parent)
        marker = core.check_record(item['completion'])
        marker.relative_to(core.ROOT)
        if (not path.is_symlink() or os.readlink(path) != item['target']
                or core.local((destination / name).parent / item['target']) != marker.parent):
            raise RuntimeError(f'Transfer publication link changed: {path}')


def prepare_task(task, stage, destination, jobs, fits, metrics, predictions, paired, receipt, controls):
    task_fits = fits.loc[fits.task.eq(task)]
    task_metrics = metrics.loc[metrics.task.eq(task)]
    task_predictions = predictions.loc[predictions.task.eq(task)]
    task_pairs = paired.loc[paired.task.eq(task)]
    (stage / 'results').mkdir(parents=True)
    for name in ('metrics.csv', 'predictions.csv.gz'):
        shutil.copyfile(core.local(core.ROOT / task / 'results' / name), stage / 'results' / name)
    task_fits.to_csv(stage / 'results/fit_coverage.csv', index=False)
    task_pairs.to_csv(stage / 'results/paired_metrics.csv', index=False)
    (stage / 'plots').mkdir()
    for plot in sorted((core.ROOT / task / 'plots').iterdir()):
        if plot.suffix in {'.png', '.pdf', '.svg', '.csv'}:
            shutil.copyfile(core.local(plot), stage / 'plots' / plot.name)
    links = write_cohort_views(stage, destination, jobs, task_fits, task_metrics, task_predictions)
    write_index(task, stage, task_metrics)
    files = [{'path': str(path.relative_to(stage)), 'bytes': path.stat().st_size, 'sha256': core.sha256(path)}
             for path in sorted(stage.rglob('*')) if not path.is_symlink() and path.is_file()]
    result = {
        'schema': 'm1000_tcga_external_publication_v1', 'task': task,
        'collection': core.record(receipt), 'controls': controls if task in CONTROL_TASKS else {},
        'metric_cells': len(task_metrics), 'prediction_rows': len(task_predictions),
        'paired_metric_cells': len(task_pairs), 'files': files, 'links': links,
    }
    (stage / 'publication.json').write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n')
    verify_tree(stage, destination, result)
    return result


def publish(jobs, fits, metrics, predictions, paired, receipt, controls):
    """Stage each complete task tree and make its publication restartable."""
    mapped = {job['job_id']: job for job in jobs}
    with tempfile.TemporaryDirectory(prefix='.transfer-publish-', dir=core.ROOT) as temporary:
        staged = Path(temporary)
        pending = []
        for task, relative in DESTINATIONS.items():
            destination = core.local(core.SHARED / relative)
            if not destination.parent.is_dir() or staged.stat().st_dev != destination.parent.stat().st_dev:
                raise RuntimeError(f'Publication destination must use the run filesystem: {destination}')
            stage = staged / task
            task_receipt = prepare_task(task, stage, destination, mapped, fits, metrics, predictions,
                                        paired, receipt, controls)
            pending.append((stage, destination, task_receipt))

        lock = core.local(core.SHARED / '.tcga_external_publication.lock')
        with lock.open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            for _, destination, task_receipt in pending:
                if destination.exists():
                    verify_tree(destination, destination, task_receipt)
            moved = []
            try:
                for stage, destination, task_receipt in pending:
                    if not destination.exists():
                        stage.rename(destination)
                        moved.append((stage, destination))
                        verify_tree(destination, destination, task_receipt)
            except BaseException:
                for stage, destination in reversed(moved):
                    destination.rename(stage)
                raise
        return [core.record(destination / 'publication.json') for _, destination, _ in pending]
