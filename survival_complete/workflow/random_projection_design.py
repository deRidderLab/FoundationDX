"""Scoped schedule and authenticated inputs for the random-projection baseline."""

from collections import Counter
import csv
from pathlib import Path


DESIGN = 'random-projection'
MODEL = 'random_projection_bilinear'
STATE = 'fixed_random'
SEED = 1729
DIMENSIONS = 128
GENES = 19205
CONCURRENCY = 40
VIEWS = {
    'breast': ('breast', 'breast/combat_transductive'),
    'colon': ('colon', 'colon/combat_transductive'),
    'melanoma_oneModel': ('melanoma_oneModel',),
    'soft_tissue_sarcoma_oneModel': ('soft_tissue_sarcoma_oneModel',),
    'melanoma_lodo': ('melanoma_lodo',),
    'soft_tissue_sarcoma_lodo': ('soft_tissue_sarcoma_lodo',),
}
TASKS = ('breast', 'colon', 'melanoma', 'soft_tissue_sarcoma')
FITS = dict(zip(VIEWS, (2, 2, 2, 2, 21, 18)))
CELLS = dict(zip(VIEWS, (4, 8, 14, 12, 24, 21)))
PREDICTIONS = dict(zip(VIEWS, (10496, 2396, 1034, 1248, 2910, 2640)))
COUNTS = {'fits': sum(FITS.values()), 'metric_cells': sum(CELLS.values()),
          'predictions': sum(PREDICTIONS.values())}
EXTERNAL_ARMS = ('none', 'combat_transductive')
LODO_ARMS = ('none', 'combat_train_only', 'combat_transductive')
METRIC_KEY = ['task', 'branch', 'cohort', 'correction']
SCORE_KEY = [*METRIC_KEY, 'sample_id']
SCHEMA = 'm1000_random_projection_v1'


def is_pilot(job):
    return ((job['view'] == 'breast' and job['correction'] == 'combat_transductive')
            or (job['view'] == 'melanoma_lodo' and job['correction'] == 'combat_train_only'
                and job['heldout_group'] == 'tcga_skcm')
            or (job['view'] == 'soft_tissue_sarcoma_lodo' and job['correction'] == 'none'
                and job['heldout_group'] == 'TCGA_SARC'))


def validate(jobs, settings):
    if (Counter(job['view'] for job in jobs) != FITS
            or len({job['job_id'] for job in jobs}) != COUNTS['fits']
            or settings.get('design') != DESIGN or settings.get('cancers') != []
            or settings.get('tasks') != list(TASKS)
            or settings.get('random_projection') != {'seed': SEED, 'dimension': DIMENSIONS, 'genes': GENES}
            or settings['bilinear'] != {'ranks': [16, 32], 'lr': .0003, 'inner_epochs': 10,
                'weight_decay': 0, 'final_epochs_external': 18, 'final_epochs_brca': 18,
                'final_epochs_lodo': 10, 'final_epochs_tcga': 10}
            or (settings['inner_seed'], settings['final_seed']) != (456, 42)):
        raise ValueError('Unexpected random-projection schedule or fitting contract')
    pilots = [index for index, job in enumerate(jobs) if is_pilot(job)]
    if len(pilots) != 3 or settings['projection_pilot_indices'] != pilots:
        raise ValueError('Expected the three locked random-projection pilots')
    for view in VIEWS:
        members = [job for job in jobs if job['view'] == view]
        lodo = view.endswith('_lodo')
        task = view.removesuffix('_lodo').removesuffix('_oneModel')
        arms = LODO_ARMS if lodo else EXTERNAL_ARMS
        groups = {job.get('heldout_group') for job in members}
        if any(job['task'] != task or job['branch'] != ('lodo' if lodo else 'external')
               or (job['family'], job['state'], job['route'], job['heads']) !=
                    ('random_projection', STATE, 'direct', ['bilinear']) for job in members):
            raise ValueError(f'Unexpected random-projection scope for {view}')
        if len(groups) != FITS[view] // len(arms):
            raise ValueError(f'Unexpected holdout group count for {view}')
        for group in groups:
            rows = [job for job in members if job.get('heldout_group') == group]
            fields = ('train_ids', 'test_ids', 'heldout_datasets') if lodo else ('training_dataset', 'external_datasets')
            if Counter(job['correction'] for job in rows) != dict.fromkeys(arms, 1) or any(
                    any(job[field] != rows[0][field] for field in fields) for job in rows):
                raise ValueError(f'Random-projection arms use different input populations in {view}/{group}')


def template(base, settings, transfer):
    from transfer_design import jobs_for

    sources = (('base', base), ('transfer', jobs_for(transfer)))
    fields = ('task', 'branch', 'correction', 'heldout_group', 'heldout_datasets',
              'train_ids', 'test_ids', 'training_dataset', 'external_datasets')
    jobs = []
    for origin, rows in sources:
        for source in rows:
            if (source['task'] not in TASKS or source['branch'] not in ('external', 'lodo')
                    or source['family'] != 'm1000' or source['state'] != 'step558000'
                    or source['route'] != 'direct' or 'bilinear' not in source['heads']):
                continue
            task = source['task']
            view = f'{task}_lodo' if source['branch'] == 'lodo' else (
                f'{task}_oneModel' if task in ('melanoma', 'soft_tissue_sarcoma') else task)
            job = {key: source[key] for key in fields if key in source}
            jobs.append(dict(job, view=view, family='random_projection', state=STATE, route='direct', heads=['bilinear'],
                             origin=origin, source_job_id=source['job_id'],
                             job_id=f'{view}_{source["correction"]}_{source["job_id"].split("_")[0]}'))
    settings = {**settings, 'design': DESIGN, 'tasks': list(TASKS), 'cancers': [],
                'routes': ['direct'], 'heads': ['bilinear'], 'states': [STATE],
                'random_projection': {'seed': SEED, 'dimension': DIMENSIONS, 'genes': GENES},
                'projection_pilot_indices': [index for index, job in enumerate(jobs) if is_pilot(job)]}
    validate(jobs, settings)
    return jobs, settings


def build_sources(root, jobs):
    """Resolve reference receipts while deferring large expression hashes to Slurm."""
    import lodo_layout
    import release

    read = release.read_json
    paths = release.Paths(root)
    original, attestation, documents = lodo_layout.read_base(paths)
    layout_path = root / lodo_layout.LAYOUT
    layout = read(layout_path)
    if layout['base_documents'] != documents or layout['status'] != 'complete':
        raise RuntimeError('Current LODO layout is not bound to the benchmark release')
    projected, _ = lodo_layout.project_release(root.name, original, attestation, layout['replacements'])
    relocated = release.Paths(root, projected['relocations'])
    checker = release.Checker(paths)
    records = {}

    def add(item, *, relocate=False):
        path = relocated.resolve(item['path']) if relocate else paths.safe(paths.package / item['path'])
        name = path.relative_to(paths.package).as_posix()
        record = {'path': name, 'bytes': item['bytes'], 'sha256': item['sha256'], 'external_tcga': False}
        if name in records and records[name] != record:
            raise RuntimeError(f'Conflicting random-projection input receipt: {name}')
        checker.record(record, direct=True)
        records[name] = record
        return name

    def current(path, expected_sha=None):
        item = (paths.record(path) if expected_sha is None else
                {'path': paths.logical(path), 'bytes': path.stat().st_size, 'sha256': expected_sha})
        return add(item)

    def artifact(marker, path, *, relocate=False):
        item, = [item for item in marker['artifacts'] if Path(item['path']).name == path.name]
        name = add(item, relocate=relocate)
        if paths.package / name != path:
            raise RuntimeError(f'Misplaced documented artifact: {path}')
        return name

    for item in documents:
        add(item)
    current(layout_path)
    inventory_path = root / 'workflow/config/input_records.json'
    datasets_path = root / 'workflow/config/datasets.json'
    current(inventory_path)
    current(datasets_path)
    registered = {item['path']: item for item in read(inventory_path)['files']}
    for item in read(datasets_path)['datasets']:
        task, cohort = item['task'], item['dataset_id']
        if task not in TASKS:
            continue
        panel = 'm1000_canonical_v2' if (task, cohort) == ('soft_tissue_sarcoma', 'TCGA_SARC') else 'm1000'
        for name in ('expression.npy', 'genes.json', 'samples.csv', 'preprocessing.json'):
            add(registered[f'Datasets/{task}/{cohort}/{panel}/{name}'])
        add(registered['Datasets/' + item['clinical']])

    transfer_root = root / 'runs/tcga-external-v1'
    transfer_path = transfer_root / 'provenance/release.json'
    current(transfer_path)
    transfer = read(transfer_path)
    if transfer['status'] != 'complete' or transfer['design'] != 'tcga-external':
        raise RuntimeError('Expected the completed TCGA-to-external reference release')
    transfer_files = {item['path']: item for item in transfer['files']}
    coverage_name = add(transfer_files[paths.logical(transfer_root / 'reports/fit_coverage.csv')])
    with (paths.package / coverage_name).open() as handle:
        transfer_units = {row['job_id']: row for row in csv.DictReader(handle) if row['head'] == 'bilinear'}
    transfer_markers = {item['path']: item for item in transfer['pooled_corrections']}
    base_units = {unit['job']['job_id']: unit for unit in projected['units']}

    def correction(folder, arm, code, *, move, receipt=None):
        complete = folder / 'complete.json'
        marker_name = current(complete) if receipt is None else add(receipt)
        marker = read(complete)
        if marker['status'] != 'complete' or marker['code_identity'] != code:
            raise RuntimeError(f'Incompatible ComBat source: {folder}')
        names = ('corrected.npy', 'batches.csv', 'audit.json') + (() if move else ('genes.json',))
        cache = {name: artifact(marker, folder / name, relocate=move) for name in names}
        audit = read(paths.package / cache['audit.json'])
        if audit['arm'] != arm or audit['r_manifest']['arm'] != arm:
            raise RuntimeError(f'Mismatched ComBat correction arm: {folder}')
        return {'marker': marker_name, **cache}

    references, corrections = {}, {}
    for job in jobs:
        source_id = job['source_job_id']
        move = job['origin'] == 'base'
        if move:
            unit = base_units[source_id]
            if any(job[key] != unit['job'][key] for key in (
                    'task', 'branch', 'route', 'correction',
                    *(('train_ids', 'test_ids', 'heldout_group') if job['branch'] == 'lodo'
                      else ('training_dataset', 'external_datasets')))):
                raise RuntimeError(f'Mismatched base partition: {source_id}')
            if job['task'] == 'soft_tissue_sarcoma' and unit['origin'] != 'sarcoma_correction':
                raise RuntimeError('Expected corrected TCGA-SARC source panel')
            folder = paths.package / unit['directory']
        else:
            unit = transfer_units[source_id]
            folder = (paths.package / unit['fit_directory']).parents[1]
            folder.relative_to(transfer_root)
        source_marker = folder / 'complete.json'
        current(source_marker, unit['source_completion_sha256'])
        executed = read(source_marker)
        if (executed['status'] != 'complete' or executed['identity'] != unit['source_job_identity']
                or executed['job']['job_id'] != source_id):
            raise RuntimeError(f'Mismatched completed M1000 unit: {source_marker}')
        head_dir = folder / 'fits/bilinear'
        head_receipt = next(item for item in executed['artifacts']
                            if item['path'].endswith('/fits/bilinear/complete.json'))
        head_name = add(head_receipt, relocate=move)
        head = read(paths.package / head_name)
        code = executed['code_identity']
        if paths.package / head_name != head_dir / 'complete.json' or head['code_identity'] != code:
            raise RuntimeError(f'Mismatched M1000 head receipt: {head_dir}')
        meta_name = artifact(head, head_dir / 'fit_meta.json', relocate=move)
        references[job['job_id']] = meta_name
        meta = read(paths.package / meta_name)
        arm = job['correction']
        if arm == 'none':
            continue
        if not move:
            folder = transfer_root / 'combat' / job['task'] / 'm1000'
            receipt = transfer_markers[paths.logical(folder / 'complete.json')]
            caches = {'global': correction(folder, arm, code, move=False, receipt=receipt)}
        elif arm == 'combat_transductive':
            caches = {'global': correction(folder / 'features/combat_global', arm, code, move=True)}
        else:
            inner = [f'fold0_inner{split["inner_fold"]}' for split in meta['inner_fold_plan']]
            caches = {tag: correction(folder / 'features' / tag / 'combat_training', arm, code, move=True)
                      for tag in (*inner, 'fold0_outer')}
        corrections[job['job_id']] = caches

    if len(references) != COUNTS['fits'] or sum(map(len, corrections.values())) != 90:
        raise RuntimeError('Incomplete random-projection source fits or ComBat cache roster')
    files = {item['path']: item for item in projected['publication_files']}
    previous = {}
    for view, folders in VIEWS.items():
        previous[view] = []
        for folder in folders:
            if view.endswith('_oneModel') or folder.endswith('/combat_transductive'):
                receipt = root / folder / 'publication.json'
                current(receipt)
                published = read(receipt)
                add(published['collection'])
                for item in published['files']:
                    if item['path'] in ('results/metrics.csv', 'results/predictions.csv.gz'):
                        path = paths.logical(root / folder / item['path'])
                        files[path] = {**item, 'path': path}
            prefix = f'{root.name}/{folder}/results'
            previous[view].append({name: add(files[f'{prefix}/{name}'])
                                   for name in ('metrics.csv', 'predictions.csv.gz')})
    return {'references': references, 'combat': corrections, 'previous': previous}, {
        'files': [records[name] for name in sorted(records)],
    }
