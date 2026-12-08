"""Schedule and input receipts for the fixed raw-expression Coxnet refit."""

from collections import Counter
from pathlib import Path

import lodo_layout
import release
import transfer_design


DESIGN = 'fixed-coxnet'
MODEL = 'raw_coxnet_fixed'
CPU_CONCURRENCY = 50
RECIPE = {'l1_ratio': 0.10, 'alpha_fraction': 0.10, 'sksurv_version': '0.27.0',
          'tol': 1e-10, 'max_iter': 1_000_000, 'retry_tol': 1e-12,
          'retry_max_iter': 2_000_000, 'relative_kkt_tolerance': 1e-3}
VIEWS = {
    'tcga': ('tcga',),
    'melanoma_lodo': ('melanoma_lodo',),
    'soft_tissue_sarcoma_lodo': ('soft_tissue_sarcoma_lodo',),
    'breast': ('breast', 'breast/combat_transductive'),
    'colon': ('colon', 'colon/combat_transductive'),
    'melanoma_oneModel': ('melanoma_oneModel',),
    'soft_tissue_sarcoma_oneModel': ('soft_tissue_sarcoma_oneModel',),
}
FITS = dict(zip(VIEWS, (125, 21, 18, 2, 2, 2, 2)))
CELLS = dict(zip(VIEWS, (25, 24, 21, 4, 8, 14, 12)))


def template(base_jobs, settings, transfer):
    jobs = [dict(job_id=f'tcga_{cancer}_fold_{fold}', view='tcga', task='tcga',
                 branch='tcga', cancer=cancer, fold=fold, correction='none')
            for cancer in settings['cancers'] for fold in range(1, 6)]
    source_jobs = ((origin, job) for origin, group in (
        ('base', base_jobs), ('transfer', transfer_design.jobs_for(transfer)))
        for job in group if job['family'] == 'penalized_cox')
    for origin, source in source_jobs:
        task = source['task']
        if source['branch'] == 'lodo':
            view = task + '_lodo'
        else:
            view = task + '_oneModel' if task in transfer_design.TASKS[:2] else task
        fields = ('task', 'branch', 'correction', 'heldout_group', 'heldout_datasets',
                  'train_ids', 'test_ids', 'training_dataset', 'external_datasets')
        job = {key: source[key] for key in fields if key in source}
        jobs.append(dict(job, view=view, fold=0, origin=origin, source_job_id=source['job_id'],
                         job_id=f'{view}_{source["correction"]}_{source["job_id"].split("_")[0]}'))
    settings = {**settings, 'design': DESIGN, 'coxnet': RECIPE, 'raw_concurrency': CPU_CONCURRENCY,
                'raw_pilot_indices': [index for index, job in enumerate(jobs) if is_pilot(job)]}
    validate(jobs, settings)
    return jobs, settings


def is_pilot(job):
    return ((job['view'] == 'tcga' and job['fold'] == 1 and job['cancer'] in ('SKCM', 'SARC'))
            or (job['view'] == 'melanoma_lodo' and job['correction'] == 'combat_train_only'
                and job['heldout_group'] == 'tcga_skcm')
            or (job['view'] == 'breast' and job['correction'] == 'combat_transductive'))


def validate(jobs, settings):
    if (Counter(job['view'] for job in jobs) != FITS
            or len({job['job_id'] for job in jobs}) != len(jobs)
            or [(job['cancer'], job['fold']) for job in jobs if job['view'] == 'tcga']
               != [(cancer, fold) for cancer in settings['cancers'] for fold in range(1, 6)]
            or len(set(settings['cancers'])) != 25):
        raise ValueError('Fixed Coxnet job counts or TCGA folds differ from the plan')
    pilots = [index for index, job in enumerate(jobs) if is_pilot(job)]
    if len(pilots) != 4 or settings['raw_pilot_indices'] != pilots:
        raise ValueError('Fixed Coxnet requires the four prespecified pilots')
    for view in VIEWS:
        if view == 'tcga':
            continue
        selected = [job for job in jobs if job['view'] == view]
        arms = Counter(job['correction'] for job in selected)
        if view.endswith('_lodo'):
            expected = {arm: FITS[view] // 3 for arm in ('none', 'combat_train_only', 'combat_transductive')}
            groups = {job['heldout_group'] for job in selected}
            if len(groups) != FITS[view] // 3:
                raise ValueError(f'Unexpected held-out groups for {view}')
            for group in groups:
                parts = [job for job in selected if job['heldout_group'] == group]
                if ({job['correction'] for job in parts} != set(expected)
                        or any((j['train_ids'], j['test_ids']) != (parts[0]['train_ids'], parts[0]['test_ids']) for j in parts)):
                    raise ValueError(f'Inconsistent arms for {view}/{group}')
        else:
            expected = {'none': 1, 'combat_transductive': 1}
            if any((j['training_dataset'], j['external_datasets']) !=
                   (selected[0]['training_dataset'], selected[0]['external_datasets']) for j in selected):
                raise ValueError(f'External arms differ in population for {view}')
        if arms != expected:
            raise ValueError(f'Wrong corrections for {view}')


def build_sources(root, jobs):
    """Bind prepared panels, corrected matrices and published tables by receipt."""
    read = release.read_json
    paths = release.Paths(root)
    manifest, base, documents = lodo_layout.read_base(paths)
    layout = read(root / lodo_layout.LAYOUT)
    if layout['base_documents'] != documents or layout['status'] != 'complete':
        raise RuntimeError('Current LODO paths are not bound to the base release')
    projected, _ = lodo_layout.project_release(root.name, manifest, base, layout['replacements'])
    relocated = release.Paths(root, projected['relocations'])
    checker = release.Checker(paths)
    records = {}

    def add(record, *, relocate=False):
        physical = relocated.resolve(record['path']) if relocate else paths.package / record['path']
        name = paths.logical(physical)
        physical.relative_to(paths.package)
        item = {**record, 'path': name, 'external_tcga': False}
        checker.record(item, direct=True)
        if name in records and records[name] != item:
            raise RuntimeError(f'Conflicting source receipts: {name}')
        records[name] = item
        return name

    def current(path):
        return add(paths.record(path))

    def saved(record):
        return read(paths.package / add(record))

    for item in documents:
        add(item)
    current(root / lodo_layout.LAYOUT)
    registered = {r['path']: r for r in read(root / 'workflow/config/input_records.json')['files']}
    inventory = read(root / 'workflow/config/datasets.json')['datasets']
    current(root / 'workflow/config/input_records.json')
    current(root / 'workflow/config/datasets.json')

    skcm_receipt = root / 'provenance/skcm_publication.json'
    current(skcm_receipt)
    skcm = read(skcm_receipt)
    if skcm['status'] != 'complete' or skcm['counts']['patients'] != 454 or skcm['counts']['events'] != 322:
        raise RuntimeError('Expected the expanded, published SKCM PFS cohort')
    collection = saved(skcm['collection'])
    prepared = saved(next(item for item in collection['inputs'] if item['path'].endswith('/prepared.json')))
    registered.update({r['path']: r for r in prepared['derived_inputs']})
    tcga_bases = {'SKCM': skcm['run'] + '/tcga/prepared/SKCM'}
    for cancer in sorted({job['cancer'] for job in jobs if job['view'] == 'tcga'}):
        prefix = tcga_bases.setdefault(cancer, f'{root.name}/tcga/prepared/{cancer}')
        for name in ('native.npy', 'native_genes.json', 'samples.csv', 'labels.csv', 'fold_assignments.csv'):
            add(registered[f'{prefix}/{name}'])

    for item in inventory:
        for name in ('expression.npy', 'genes.json', 'samples.csv', 'preprocessing.json'):
            add(registered[f'Datasets/{item["task"]}/{item["dataset_id"]}/native/{name}'])
        add(registered['Datasets/' + item['clinical']])

    transfer_root = root / 'runs/tcga-external-v1'
    current(transfer_root / 'provenance/release.json')
    transfer = read(transfer_root / 'provenance/release.json')
    if transfer['status'] != 'complete' or transfer['design'] != transfer_design.DESIGN:
        raise RuntimeError('Missing completed TCGA-to-external release')
    transfer_markers = {r['path']: r for r in transfer['pooled_corrections']}
    units = {unit['job']['job_id']: unit for unit in projected['units']}
    combat, lodo_genes = {}, {}
    for job in jobs:
        if job['branch'] == 'lodo':
            unit = units[job['source_job_id']]
            old_job = unit['job']
            if any(job[k] != old_job[k] for k in ('train_ids', 'test_ids', 'heldout_group', 'correction')):
                raise RuntimeError(f'Locked LODO partition changed: {job["job_id"]}')
            directory = paths.package / unit['directory']
            marker = directory / 'complete.json'
            add({'path': paths.logical(marker), 'bytes': marker.stat().st_size,
                 'sha256': unit['source_completion_sha256']})
            fitted = read(marker)
            head_marker = next(r for r in fitted['artifacts'] if r['path'].endswith('/fits/cox/complete.json'))
            head = read(paths.package / add(head_marker, relocate=True))
            meta = next(r for r in head['artifacts'] if r['path'].endswith('/fit_meta.json'))
            lodo_genes[job['job_id']] = add(meta, relocate=True)
            if job['correction'] == 'none':
                continue
            suffix = ('combat_global' if job['correction'] == 'combat_transductive'
                      else 'outer/combat_training')
            path = directory / 'features' / suffix / 'complete.json'
            completion = current(path)
            document = read(path)
            if document['code_identity'] != fitted['code_identity']:
                raise RuntimeError(f'Wrong source correction code for {job["job_id"]}')
        elif job['correction'] == 'combat_transductive':
            path = transfer_root / 'combat' / job['task'] / 'native/complete.json'
            completion = add(transfer_markers[paths.logical(path)])
            document = read(path)
        else:
            continue
        if document['status'] != 'complete':
            raise RuntimeError(f'Incomplete correction: {path}')
        relocate = job['branch'] == 'lodo'
        names = ('corrected.npy', 'batches.csv', 'audit.json') + (() if relocate else ('genes.json',))
        selected = {Path(r['path']).name: add(r, relocate=relocate)
                    for r in document['artifacts'] if Path(r['path']).name in names}
        if set(selected) != set(names) or any((paths.package / name).parent != path.parent for name in selected.values()):
            raise RuntimeError(f'Incorrect correction contents: {path}')
        combat[job['job_id']] = {'marker': completion, **selected}
    if len(combat) != 30 or len(lodo_genes) != 39:
        raise RuntimeError('Expected 30 corrected matrices and 39 locked LODO gene schemas')

    historical_files = {r['path']: r for r in (*projected['publication_files'], *skcm['active_files'])}
    previous = {}
    for view, folders in VIEWS.items():
        previous[view] = []
        for folder in folders:
            if view.endswith('_oneModel') or folder.endswith('/combat_transductive'):
                receipt = root / folder / 'publication.json'
                current(receipt)
                publication = read(receipt)
                saved(publication['collection'])
                for r in publication['files']:
                    if r['path'] in ('results/metrics.csv', 'results/predictions.csv.gz'):
                        name = paths.logical(root / folder / r['path'])
                        historical_files[name] = {**r, 'path': name}
            prefix = f'{root.name}/{folder}/results'
            previous[view].append({name: add(historical_files[f'{prefix}/{name}'])
                                   for name in ('metrics.csv', 'predictions.csv.gz')})
    folds = {name: add(historical_files[f'{root.name}/tcga/results/{name}'])
             for name in ('tcga_cindex_by_fold.csv', 'tcga_fold_standardization.csv')}
    sources = {'tcga': tcga_bases, 'combat': combat, 'lodo_gene_meta': lodo_genes,
               'previous': previous, 'tcga_fold_tables': folds, 'fit_counts': FITS, 'metric_counts': CELLS}
    return sources, {'files': [records[key] for key in sorted(records)]}
