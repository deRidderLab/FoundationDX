#!/usr/bin/env python3
"""Stage, attest and journal a reversible consolidation of finished executions."""
from pathlib import Path
import argparse
import csv
import getpass
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import fcntl
import tempfile
from functools import wraps
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'survival_complete_glmnet_v3/recovery/time_safe_warm_refit'
SOURCE_IDENTITY = 'ea08899e536ad73cbc4f27da5452ca629aa9cfaf4e05ce6b9bf1ce58067b9d9b'
ORIGINAL = 'survival_complete'
SARC = 'survival_complete_sts_v2'
RAW = 'survival_complete_glmnet_v3'
ARCHIVE = 'survival_complete/archive/executions'
STATIC_FOLDERS = ('common', 'vendor', 'scripts', 'slurm', 'tests', 'config', 'provenance', 'reports')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def no_symlinks(path):
    if path.is_symlink():
        raise RuntimeError('Refusing to migrate a symlink: ' + str(path))
    if path.is_dir():
        for directory, folders, files in os.walk(path, followlinks=False):
            for name in folders + files:
                child = Path(directory) / name
                if child.is_symlink():
                    raise RuntimeError('Refusing to migrate a tree containing a symlink: ' + str(child))


def assert_idle(paths):
    result = subprocess.run(['squeue', '-u', getpass.getuser(), '-h', '-o', '%i|%j|%T|%Z'],
                            check=True, capture_output=True, text=True)
    roots = [paths.package / name for name in (ORIGINAL, SARC, RAW)]
    active = []
    for line in result.stdout.splitlines():
        fields = line.split('|', 3)
        if len(fields) != 4:
            raise RuntimeError('Malformed scheduler state; cannot establish idle sources')
        workdir = Path(fields[3])
        if (any(workdir == root or root in workdir.parents for root in roots)
                or fields[1].startswith(('m1000_complete_', 'm1000_sarc_v2_', 'm1000_glmnet_'))):
            active.append(fields[0])
    if active:
        raise RuntimeError('Source workspaces still have active jobs: ' + ','.join(active))


def parent_snapshot_items(root):
    items = [Path(name) for name in STATIC_FOLDERS if (root / name).exists()]
    items += [Path(name) for name in ('README.md', 'index.html') if (root / name).exists()]
    for task in release.TASKS:
        items += [Path(task) / folder for folder in ('plots', 'results') if (root / task / folder).exists()]
    return items


def build_plan(root=ROOT):
    paths = release.Paths(root)
    if paths.root.name != ORIGINAL:
        raise RuntimeError('Consolidation target must be the canonical survival_complete directory')
    if (paths.root / 'provenance/consolidation.json').exists():
        raise RuntimeError('Consolidation already exists; verify it instead of applying again')
    if (paths.root / 'provenance/release.json').exists():
        raise RuntimeError('Unexpected canonical release exists; inspect it before migration')
    source_root = paths.package / SOURCE
    cfg = release.read_json(source_root / 'config/replacement.json')
    jobs = release.read_json(source_root / 'config/jobs.json')
    source_attestation = release.read_json(source_root / 'provenance/release.json')
    if (source_attestation.get('status') != 'complete' or source_attestation.get('new_final_heads') != 1644
            or source_attestation.get('metric_cells') != 1054 or source_attestation.get('paper_ready') is not False
            or source_attestation.get('code_identity') != SOURCE_IDENTITY
            or source_attestation.get('historical_cox_folds_reused') != 250
            or source_attestation.get('historical_cox_refits') != 0
            or source_attestation.get('raw_L2_used_in_main_results') is not False):
        raise RuntimeError('The source is not the expected verified 383-unit release')
    route = release.read_json(source_root / 'provenance/reuse_plan.json')
    if (route.get('completed_original_indices') != [] or route.get('recovery_indices') != cfg['raw_indices']
            or route.get('strict_refit_strategy') != 'descending_lambda_prefix'):
        raise RuntimeError('Source route permits an obsolete raw-expression execution')
    receipts = release.read_json(source_root / 'provenance/collection_origins.json')['jobs']
    receipts = {r['source_job_id']: r for r in receipts}
    expected = {'original': 270, 'sarcoma_correction': 72, 'raw_cox': 41}
    roots = {'original': ORIGINAL, 'sarcoma_correction': SARC, 'raw_cox': SOURCE, 'raw_history': RAW}
    seals = {'original': cfg['origins'][ORIGINAL]['code_identity'],
             'sarcoma_correction': cfg['origins'][SARC]['code_identity'],
             'raw_history': cfg['origins'][RAW]['code_identity'],
             'raw_cox': source_attestation['code_identity']}
    origins = {key: release.capture_origin(paths, value, seals[key]) for key, value in roots.items()}
    raw, sarc = set(cfg['raw_indices']), set(cfg['sts_indices'])
    if len(jobs) != 383 or len(raw) != 41 or len(sarc) != 72 or raw & sarc:
        raise RuntimeError('The selected scientific schedule changed')
    mappings = [{'old': SARC, 'new': ARCHIVE + '/sarcoma_correction'},
                {'old': RAW, 'new': ARCHIVE + '/raw_cox'}]
    units, promotions, collisions = [], [], []
    for index, job in enumerate(jobs):
        origin = 'raw_cox' if index in raw else 'sarcoma_correction' if index in sarc else 'original'
        old_dir = roots[origin] + '/' + job['task'] + '/outputs/' + job['job_id']
        directory = ORIGINAL + '/' + job['task'] + '/outputs/' + job['job_id']
        receipt = receipts[job['job_id']]
        if receipt['source_code_identity'] != seals[origin]:
            raise RuntimeError('Collector selected an unexpected source identity')
        units.append({'job': job, 'origin': origin, 'old_directory': old_dir, 'directory': directory,
                      'source_job_identity': receipt['source_job_identity'],
                      'source_completion_sha256': receipt['source_completion_sha256']})
        if origin != 'original':
            if not (paths.package / old_dir / 'complete.json').is_file():
                raise RuntimeError('Selected replacement is incomplete: ' + old_dir)
            if (paths.package / directory).exists():
                if index not in raw:
                    raise RuntimeError('Unexpected canonical SARC collision: ' + directory)
                archived = ARCHIVE + '/original/' + job['task'] + '/outputs/' + job['job_id']
                collisions.append({'source': directory, 'destination': archived})
                mappings.append({'old': directory, 'new': archived})
            mappings.append({'old': old_dir, 'new': directory})
            promotions.append({'source': old_dir, 'destination': directory})
    if len(collisions) != 15:
        raise RuntimeError('Expected exactly the 15 retained original L2 directory collisions')
    bic = RAW + '/tcga/baselines/penalized_cox_bic'
    canonical_bic = ORIGINAL + '/tcga/baselines/penalized_cox_bic'
    if (paths.package / canonical_bic).exists():
        raise RuntimeError('Canonical BIC destination already exists')
    mappings.append({'old': bic, 'new': canonical_bic})
    promotions.append({'source': bic, 'destination': canonical_bic})
    snapshot = parent_snapshot_items(paths.root)
    for relative in snapshot:
        mappings.append({'old': ORIGINAL + '/' + str(relative), 'new': ARCHIVE + '/original/' + str(relative)})
    log_move = None
    if (paths.root / 'logs').exists():
        log_move = {'source': ORIGINAL + '/logs', 'destination': ARCHIVE + '/original/logs'}
        mappings.append({'old': log_move['source'], 'new': log_move['destination']})
    protected = [paths.record(p) for p in release.code_files(paths.root, paths.package)]
    protected += [paths.record(paths.root / 'provenance' / (name + '.json')) for name in ('staging', 'prepared', 'encoders')]
    archived_markers = []
    for collision in collisions:
        for path in sorted((paths.package / collision['source']).rglob('complete.json')):
            value = release.read_json(path)
            archived_markers.append({'path': paths.logical(path), 'sha256': release.sha256(path),
                                     'code_identity': value['code_identity']})
    return {'schema': release.SCHEMA, 'status': 'planned', 'source_root': SOURCE,
            'source_release': paths.record(source_root / 'provenance/release.json'),
            'source_release_attestation': source_attestation, 'origins': origins,
            'relocations': mappings, 'units': units, 'expected_units': expected,
            'protected_files': protected, 'archived_completion_markers': archived_markers,
            'snapshot_items': [str(p) for p in snapshot], 'collisions': collisions,
            'promotions': promotions, 'log_move': log_move, 'published_files': []}


def rebase_coverage(source, destination, units):
    lookup = {u['job']['job_id']: u for u in units}
    with source.open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    if len(rows) != 1644 or 'fit_directory' not in fields:
        raise RuntimeError('Unexpected source fit-coverage table')
    for row in rows:
        unit = lookup[row['job_id']]
        old_prefix = unit['old_directory'] + '/fits'
        if not row['fit_directory'].startswith(old_prefix + '/'):
            raise RuntimeError('Fit row points outside its authenticated selected unit')
        row['fit_directory'] = unit['directory'] + '/fits' + row['fit_directory'][len(old_prefix):]
    with destination.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def allowed_asset(relative, declared_links=()):
    parts = relative.parts
    if not parts or relative.is_absolute() or '..' in parts:
        return False
    if parts[0] not in {*release.TASKS, 'reports', 'README.md', 'index.html'}:
        return False
    if parts[0] in release.TASKS and len(parts) > 1:
        if parts[1] in {'prepared', 'splits', 'baselines', 'config'}:
            return False
        if parts[1] == 'outputs':
            folder = 'by_cancer' if parts[0] == 'tcga' else 'by_cohort'
            return (len(parts) >= 5 and parts[2] == folder and
                    ((len(parts) == 5 and parts[-1] in {'metrics.csv', 'predictions.csv.gz', 'fit_index.csv'})
                     or str(relative) in declared_links))
    return True


def stage_assets(paths, plan, transaction, assets=None):
    staging = transaction / 'publish'
    staging.mkdir()
    original = transaction / 'original_snapshot'
    original.mkdir()
    plan['snapshot_files'] = []
    for relative in plan['snapshot_items']:
        source = paths.root / relative
        destination = original / relative
        no_symlinks(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination)
            snapshot_sources = [p for p in source.rglob('*') if p.is_file()]
        else:
            shutil.copy2(source, destination)
            snapshot_sources = [source]
        plan['snapshot_files'] += [paths.record(p) for p in snapshot_sources]
    if plan['log_move']:
        logs = paths.package / plan['log_move']['source']
        no_symlinks(logs)
        plan['snapshot_files'] += [paths.record(p) for p in sorted(logs.rglob('*')) if p.is_file()]
    source_root = paths.package / SOURCE
    records = {item['path']: item for item in plan['source_release_attestation']['files']}
    relative_files = []
    relative_files += [p.relative_to(source_root) for p in (source_root / 'reports').glob('*') if p.is_file()]
    relative_files.append(Path('index.html'))
    for task in release.TASKS:
        for folder in ('results', 'plots'):
            relative_files += [p.relative_to(source_root) for p in (source_root / task / folder).glob('*') if p.is_file()]
    for relative in sorted(relative_files):
        source = paths.safe(source_root / relative)
        record = records.get(paths.logical(source))
        if record is None or paths.record(source) != {k: record[k] for k in ('path', 'bytes', 'sha256')}:
            raise RuntimeError('Published source is outside its release attestation: ' + str(source))
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        rebased = relative == Path('reports/fit_coverage.csv')
        if rebased:
            rebase_coverage(source, destination, plan['units'])
        copied_record = paths.record(destination)
        copied_record['path'] = paths.logical(paths.root / relative)
        plan['published_files'].append({'source': record, 'destination': copied_record,
                                        'fit_coverage_rebased': rebased})
    if assets:
        assets = paths.safe(assets)
        assets.relative_to(paths.root / 'workflow')
        no_symlinks(assets)
        for source in sorted(assets.rglob('*')):
            if not source.is_file():
                continue
            relative = source.relative_to(assets)
            if not allowed_asset(relative):
                raise RuntimeError('Staged asset would modify protected execution content: ' + str(relative))
            destination = staging / relative
            if destination.exists() and release.sha256(source) != release.sha256(destination):
                raise RuntimeError('Staged asset would rewrite an attested release file: ' + str(relative))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    browse_path = paths.root / 'workflow/browse.py'
    if not browse_path.is_file():
        raise RuntimeError('The cohort browsing builder must exist before consolidation')
    spec = importlib.util.spec_from_file_location('_consolidation_browse', browse_path)
    browse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(browse)
    staged_map = {u['directory']: str(paths.package / u['old_directory']) for u in plan['units']}
    staged_map[ORIGINAL + '/tcga/baselines/penalized_cox_bic'] = str(paths.package / RAW / 'tcga/baselines/penalized_cox_bic')
    plan['browse'] = browse.build_browse_views(paths.root, source_root=staging, output_root=staging,
        package_root=paths.package, jobs_path=source_root / 'config/jobs.json', staged_assets=staged_map)
    release.verify_browse_links(paths, plan, staging=staging)
    # Existing TCGA links are an established browsing surface; identical links
    # remain untouched, and conflicting destinations require explicit review.
    for item in plan['browse']['links']:
        if item['path'].startswith('tcga/outputs/by_cancer/'):
            destination = paths.root / item['path']
            if os.path.lexists(destination) and (not destination.is_symlink() or os.readlink(destination) != item['target']):
                raise RuntimeError('Existing TCGA browsing link conflicts: ' + str(destination))
    plan['publication_files'] = []
    for path in sorted(p for p in staging.rglob('*') if p.is_file() and not p.is_symlink()):
        item = paths.record(path)
        item['path'] = paths.logical(paths.root / path.relative_to(staging))
        plan['publication_files'].append(item)
    return staging, original


class Journal:
    def __init__(self, paths, directory):
        self.paths, self.directory = paths, directory
        self.path = directory / 'journal.json'
        self.value = {'schema': release.SCHEMA, 'status': 'staged', 'moves': [], 'root': str(paths.root)}
        self.save()

    def save(self):
        atomic_json(self.path, self.value)

    def move(self, source, destination, *, link=False):
        def safe_leaf(path):
            path = Path(os.path.abspath(path))
            return self.paths.safe(path.parent) / path.name if link else self.paths.safe(path)
        source, destination = safe_leaf(source), safe_leaf(destination)
        if not os.path.lexists(source) or os.path.lexists(destination):
            raise RuntimeError('Unsafe rename source/destination: ' + str(source) + ' -> ' + str(destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.lstat().st_dev != destination.parent.stat().st_dev:
            raise RuntimeError('Consolidation requires same-filesystem atomic renames')
        if link and not source.is_symlink():
            raise RuntimeError('A declared symlink move is not a symlink')
        entry = {'source': str(source), 'destination': str(destination), 'status': 'planned',
                 'kind': 'symlink' if link else 'artifact'}
        self.value['moves'].append(entry)
        self.save()
        source.rename(destination)
        entry['status'] = 'done'
        self.save()


def rollback(transaction, root=ROOT):
    paths = release.Paths(root)
    transaction = paths.safe(transaction)
    transaction.relative_to(paths.root / 'workflow/.transactions')
    journal = release.read_json(transaction / 'journal.json')
    if journal.get('root') != str(paths.root) or journal.get('schema') != release.SCHEMA:
        raise RuntimeError('Rollback journal belongs to a different root')
    for item in reversed(journal['moves']):
        if item.get('status') == 'rolled_back':
            continue
        def safe_leaf(value):
            value = Path(value)
            return paths.safe(value.parent) / value.name if item.get('kind') == 'symlink' else paths.safe(value)
        source, destination = safe_leaf(item['source']), safe_leaf(item['destination'])
        if not os.path.lexists(source) and os.path.lexists(destination):
            source.parent.mkdir(parents=True, exist_ok=True)
            destination.rename(source)
        elif not (os.path.lexists(source) and not os.path.lexists(destination)):
            raise RuntimeError('Ambiguous rollback state; refusing to overwrite: ' + str(source))
        item['status'] = 'rolled_back'
        atomic_json(transaction / 'journal.json', journal)
    journal['status'] = 'rolled_back'
    atomic_json(transaction / 'journal.json', journal)
    return {'status': 'rolled_back', 'transaction': str(transaction)}


def exclusive(function):
    @wraps(function)
    def wrapped(root=ROOT, *args, **kwargs):
        paths = release.Paths(root)
        with (paths.root / 'workflow/.consolidation.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Another consolidation/rollback operation owns this workspace') from error
            return function(root, *args, **kwargs)
    return wrapped


@exclusive
def apply(root=ROOT, staged_assets=None, full=False):
    paths = release.Paths(root)
    assert_idle(paths)
    plan = build_plan(root)
    plan['publication_tool_files'] = [paths.record(paths.root / 'workflow' / name)
                                      for name in ('consolidate.py', 'release.py', 'browse.py')]
    transaction_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    transaction = paths.root / 'workflow/.transactions' / transaction_id
    transaction.mkdir(parents=True)
    plan['transaction'] = transaction_id
    atomic_json(transaction / 'plan.json', plan)
    staging, original = stage_assets(paths, plan, transaction, staged_assets)
    # Source code and every required result copy are checked before any source moves.
    checker = release.Checker(paths, full)
    release.verify_origins(checker, plan['origins'])
    for item in plan['protected_files']:
        checker.record(item, force=True, direct=True)
    release.verify_units(checker, plan, relocated=False)
    for name in (SARC, RAW):
        no_symlinks(paths.package / name)
    assert_idle(paths)
    journal = Journal(paths, transaction)
    try:
        journal.value['status'] = 'moving'; journal.save()
        journal.move(original, paths.package / ARCHIVE / 'original')
        if plan['log_move']:
            journal.move(paths.package / plan['log_move']['source'], paths.package / plan['log_move']['destination'])
        for item in plan['collisions']:
            journal.move(paths.package / item['source'], paths.package / item['destination'])
        for name, destination in ((SARC, 'sarcoma_correction'), (RAW, 'raw_cox')):
            journal.move(paths.package / name, paths.package / ARCHIVE / destination)
        archive_paths = release.Paths(root, [{'old': SARC, 'new': ARCHIVE + '/sarcoma_correction'},
                                            {'old': RAW, 'new': ARCHIVE + '/raw_cox'}])
        for item in plan['promotions']:
            journal.move(archive_paths.resolve(item['source']), paths.package / item['destination'])
        # Retire stale report/figure/result files as well as replacing current names.
        for relative in [Path('reports'), *(Path(t) / f for t in release.TASKS for f in ('results', 'plots'))]:
            directory = paths.root / relative
            for old in sorted(p for p in directory.rglob('*') if p.is_file()):
                name = old.relative_to(paths.root)
                if not (staging / name).exists():
                    journal.move(old, transaction / 'backups' / name)
        # Install files individually; every replaced file is journaled into the transaction backup.
        declared_links = {item['path'] for item in plan['browse']['links']}
        for source in sorted(p for p in staging.rglob('*') if p.is_file() or p.is_symlink()):
            relative = source.relative_to(staging)
            destination = paths.root / relative
            if not allowed_asset(relative, declared_links):
                raise RuntimeError('Generated publication would modify protected content: ' + str(relative))
            if os.path.lexists(destination):
                if source.is_symlink() and destination.is_symlink() and os.readlink(source) == os.readlink(destination):
                    continue
                if not source.is_symlink() and not destination.is_symlink() and destination.is_file() and release.sha256(source) == release.sha256(destination):
                    continue
                journal.move(destination, transaction / 'backups' / relative, link=destination.is_symlink())
            journal.move(source, destination, link=source.is_symlink())
        plan['status'] = 'complete'
        published = plan['publication_files']
        summary = {key: value for key, value in plan['source_release_attestation'].items() if key != 'files'}
        summary.update(schema=release.SCHEMA, files=sorted(published, key=lambda x: x['path']),
                       original_release=plan['source_release'], transaction=transaction_id,
                       publication_code_identity=release.digest({r['path']: r['sha256'] for r in plan['publication_tool_files']}),
                       attestation='Original execution seals retained; relocation authenticated separately')
        # Verify the fully relocated graph before publishing either completion document.
        checker.markers.clear()
        verified = release.verify(root, full=full, manifest=plan, release_document=summary, _checker=checker)
        plan['verification'] = verified
        manifest_stage = transaction / 'consolidation.json'
        atomic_json(manifest_stage, plan)
        summary['consolidation_manifest_sha256'] = release.sha256(manifest_stage)
        release_stage = transaction / 'release.json'
        atomic_json(release_stage, summary)
        for source, name in ((manifest_stage, 'consolidation.json'), (release_stage, 'release.json')):
            destination = paths.root / 'provenance' / name
            if destination.exists():
                journal.move(destination, transaction / 'backups/provenance' / name)
            journal.move(source, destination)
        journal.value['status'] = 'complete'; journal.save()
        return verified
    except Exception:
        journal.value['status'] = 'failed'; journal.save()
        rollback(transaction, root)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--rollback', type=Path, metavar='TRANSACTION')
    parser.add_argument('--staged-assets', type=Path)
    parser.add_argument('--full', action='store_true', help='Hash large binary models and feature arrays too')
    args = parser.parse_args()
    if args.dry_run:
        plan = build_plan()
        result = {'status': 'dry_run', 'read_only': True, 'units': len(plan['units']), 'heads': 1644,
                  'metric_cells': 1054, 'selected_unit_moves': len(plan['promotions']) - 1,
                  'historical_BIC_move': True, 'retired_L2_directory_moves': len(plan['collisions']),
                  'original_log_directory_archived': bool(plan['log_move']),
                  'sibling_archives': [ARCHIVE + '/sarcoma_correction', ARCHIVE + '/raw_cox'],
                  'source_code_identity': plan['source_release_attestation']['code_identity']}
    elif args.apply:
        result = apply(staged_assets=args.staged_assets, full=args.full)
    elif args.verify:
        result = release.verify(ROOT, full=args.full)
    else:
        @exclusive
        def locked_rollback(root):
            assert_idle(release.Paths(root))
            return rollback(args.rollback, root)
        result = locked_rollback(ROOT)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
