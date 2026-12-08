#!/usr/bin/env python3
"""Relocate the completed LODO branches while retaining their sealed release."""

import argparse
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path

import consolidate
import release


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'm1000_survival_lodo_layout_v1'
LAYOUT = Path('provenance/lodo_layout.json')
BASE_DOCUMENTS = (Path('provenance/consolidation.json'), Path('provenance/release.json'))
TASK_FOLDERS = {
    'melanoma': 'melanoma_lodo',
    'soft_tissue_sarcoma': 'soft_tissue_sarcoma_lodo',
}
COVERAGE = Path('reports/fit_coverage.csv')
INPUT_RECORDS = Path('workflow/config/input_records.json')
TRANSACTION_PREFIX = 'lodo_layout_'


def task_path(relative):
    relative = Path(relative)
    if relative.parts and relative.parts[0] in TASK_FOLDERS:
        return Path(TASK_FOLDERS[relative.parts[0]], *relative.parts[1:])
    return relative


def package_path(value, root_name):
    # Preserve the spelling of all unrelated paths, including registered TCGA
    # paths relative to the M1000 package.
    prefix = root_name + '/'
    if not value.startswith(prefix):
        return value
    task, separator, tail = value[len(prefix):].partition('/')
    return prefix + TASK_FOLDERS.get(task, task) + separator + tail


def read_base(paths):
    records = [paths.record(paths.root / relative) for relative in BASE_DOCUMENTS]
    manifest, attestation = [release.read_json(paths.package / record['path']) for record in records]
    if (manifest.get('schema') != release.SCHEMA
            or manifest.get('status') != 'complete'
            or attestation.get('status') != 'complete'
            or attestation.get('consolidation_manifest_sha256') != records[0]['sha256']
            or attestation['files'] != sorted(manifest['publication_files'], key=lambda item: item['path'])):
        raise RuntimeError('Incompatible original consolidation and release')
    return manifest, attestation, records


def presentation_paths(manifest):
    views = [Path(row['path']) / 'fit_index.csv' for row in manifest['browse']['views']
             if row['task'] in TASK_FOLDERS]
    if len(views) != 15 or len(set(views)) != 15:
        raise RuntimeError('Expected 15 LODO fit indexes in the original release')
    return sorted([Path('README.md'), Path('index.html'), COVERAGE, INPUT_RECORDS, *views])


def split_paths(root_name):
    return {f'{root_name}/{task}/splits/{name}' for task in TASK_FOLDERS
            for name in ('modeling_population.csv', 'outer_groups.json')}


def rebase_inputs(data, root_name):
    inputs = json.loads(data)
    found = set()
    for record in inputs['files']:
        source = record['path']
        destination = package_path(source, root_name)
        if source != destination:
            if source in found:
                raise RuntimeError('Duplicate LODO input record: ' + source)
            found.add(source)
            record['path'] = destination
    if found != split_paths(root_name):
        raise RuntimeError('The active config must relocate exactly the four LODO split records')
    return inputs


def rebase_csv(data, columns, root_name):
    reader = csv.DictReader(io.StringIO(data, newline=''))
    if not set(columns) <= set(reader.fieldnames or ()):
        raise RuntimeError('A report is missing a canonical artifact path column')
    result = io.StringIO(newline='')
    writer = csv.DictWriter(result, fieldnames=reader.fieldnames)
    writer.writeheader()
    for row in reader:
        for name in columns:
            row[name] = package_path(row[name], root_name)
        writer.writerow(row)
    return result.getvalue()


def render(relative, original, root_name):
    source = original.decode('utf-8')
    if relative == INPUT_RECORDS:
        return (json.dumps(rebase_inputs(source, root_name), indent=2, sort_keys=True,
                           allow_nan=False) + '\n').encode('utf-8')
    if relative == COVERAGE:
        return rebase_csv(source, ('fit_directory',), root_name).encode('utf-8')
    if relative.name == 'fit_index.csv':
        return rebase_csv(source, ('job_directory', 'fit_directory', 'prediction_file'),
                          root_name).encode('utf-8')
    if relative == Path('README.md'):
        for task, folder in TASK_FOLDERS.items():
            name = task.replace('_', ' ')
            source = source.replace(f'[{name}]({task}/', f'[{name} LODO]({folder}/')
    elif relative == Path('index.html'):
        for task, folder in TASK_FOLDERS.items():
            source = source.replace(f'{task}/', f'{folder}/')
            source = source.replace(f'<h2>{task}</h2>', f'<h2>{task.replace("_", " ")} LODO</h2>')
    else:
        raise RuntimeError('Unexpected presentation artifact: ' + str(relative))
    return source.encode('utf-8')


def original_records(paths, manifest):
    publications = {record['path']: record for record in manifest['publication_files']}
    originals = {}
    for relative in presentation_paths(manifest):
        record = paths.record(paths.root / relative)
        if relative != INPUT_RECORDS and publications.get(record['path']) != record:
            raise RuntimeError('Original presentation artifact changed: ' + str(relative))
        originals[relative] = record
    return originals


def project_release(root_name, original, attestation, replacements):
    """Keep v1 identities and resolve only their physical destinations."""
    retired = {entry['original']['path']: entry['archived']['path'] for entry in replacements}

    def destination(record):
        path = record['path']
        return {**record, 'path': retired.get(path, package_path(path, root_name))}

    relocations = [{**row, 'new': package_path(row['new'], root_name)}
                   for row in original['relocations']]
    relocations.extend({'old': f'{root_name}/{task}', 'new': f'{root_name}/{folder}'}
                       for task, folder in TASK_FOLDERS.items())
    published = [destination(record) for record in original['publication_files']]
    projected = {
        **original,
        'relocations': relocations,
        'units': [{**unit, 'directory': package_path(unit['directory'], root_name)}
                  for unit in original['units']],
        'publication_files': published,
        'published_files': [{**row, 'destination': destination(row['destination'])}
                            for row in original['published_files']],
        'browse': {**original['browse'],
                   'links': [link for link in original['browse']['links']
                             if Path(link['path']).parts[0] not in TASK_FOLDERS]},
    }
    return projected, {**attestation, 'files': sorted(published, key=lambda item: item['path'])}


def verify_moved_links(paths, original, projected):
    allowed = {unit['directory'] for unit in projected['units']}
    expected = set()
    for entry in original['browse']['links']:
        relative = Path(entry['path'])
        if relative.parts[0] not in TASK_FOLDERS:
            continue
        if relative.is_absolute() or '..' in relative.parts or relative.parts[1:3] != ('outputs', 'by_cohort'):
            raise RuntimeError('Invalid original LODO browsing path: ' + str(relative))
        link = paths.root / task_path(relative)
        paths.safe(link.parent)
        if link in expected or not link.is_symlink() or os.readlink(link) != entry['target']:
            raise RuntimeError('Relocated browsing link changed: ' + str(link))
        canonical = package_path(entry['canonical_target'], paths.root.name)
        if canonical not in allowed or Path(entry['target']).is_absolute():
            raise RuntimeError('Invalid LODO browsing target: ' + str(link))
        target = paths.safe(link.parent / entry['target'])
        if target != paths.package / canonical or not target.is_dir():
            raise RuntimeError('Relocated browsing target differs: ' + str(link))
        expected.add(link)
    actual = {link for folder in TASK_FOLDERS.values()
              for link in (paths.root / folder / 'outputs/by_cohort').rglob('*') if link.is_symlink()}
    if actual != expected:
        raise RuntimeError('Relocated LODO browsing link inventory differs')


def archive_root(transaction):
    if not (transaction.startswith(TRANSACTION_PREFIX)
            and transaction == Path(transaction).name
            and '..' not in transaction):
        raise RuntimeError('Invalid LODO transaction name: ' + transaction)
    return Path('archive/layouts') / transaction


def verify_layout(paths, layout, full, *, skcm=None):
    manifest, attestation, records = read_base(paths)
    if (layout.get('schema') != SCHEMA or layout.get('status') != 'complete'
            or layout.get('task_folders') != TASK_FOLDERS
            or layout.get('base_documents') != records):
        raise RuntimeError('The LODO layout does not bind the original release')
    for original, target in TASK_FOLDERS.items():
        if os.path.lexists(paths.root / original) or not paths.safe(paths.root / target).is_dir():
            raise RuntimeError('Incomplete LODO directory rename: ' + original)

    checker = release.Checker(paths, full)
    archived = archive_root(layout['transaction'])
    sources = {record['path']: record for record in manifest['publication_files']}
    expected = presentation_paths(manifest)
    replacements = layout['replacements']
    if len(replacements) != len(expected):
        raise RuntimeError('Unexpected LODO presentation inventory')
    for relative, entry in zip(expected, replacements):
        original = entry['original']
        if original['path'] != paths.logical(paths.root / relative):
            raise RuntimeError('Unexpected original presentation artifact: ' + str(relative))
        if relative != INPUT_RECORDS and original != sources.get(original['path']):
            raise RuntimeError('The archived presentation artifact does not match the sealed release')
        archive_path = paths.logical(paths.root / archived / relative)
        if entry['archived'] != {**original, 'path': archive_path}:
            raise RuntimeError('Archived presentation identity differs: ' + str(relative))
        active_path = paths.logical(paths.root / task_path(relative))
        if entry['active']['path'] != active_path:
            raise RuntimeError('Unexpected active presentation path: ' + str(relative))
        source = checker.record(entry['archived'], force=True, direct=True)
        active = checker.record(entry['active'], force=True, direct=True)
        if render(relative, source.read_bytes(), paths.root.name) != active.read_bytes():
            raise RuntimeError('Presentation changed beyond the recorded path update: ' + str(active))
        if relative == INPUT_RECORDS:
            expected_inputs = {package_path(path, paths.root.name) for path in split_paths(paths.root.name)}
            for record in release.read_json(active)['files']:
                if record['path'] in expected_inputs:
                    checker.record(record, force=True, direct=True)

    projected, projected_release = project_release(paths.root.name, manifest, attestation, replacements)
    verify_moved_links(paths, manifest, projected)
    import skcm_publication

    current = paths.root / skcm_publication.RECEIPT
    if skcm is None and current.exists():
        skcm = release.read_json(paths.safe(current))
    if skcm is not None:
        projected, projected_release = skcm_publication.project(paths, projected, projected_release, skcm, checker)
    result = release.verify(paths.root, full=full, manifest=projected, release_document=projected_release,
                            _checker=checker)
    details = {**result, 'layout_transaction': layout['transaction'], 'task_folders': TASK_FOLDERS,
               'browse_links': len(manifest['browse']['links'])}
    if skcm is not None:
        details['active_skcm_pfs'] = {'run': skcm['run'], **skcm['counts']}
    return details


def verify(root=ROOT, full=False, *, skcm=None):
    paths = release.Paths(root)
    path = paths.root / LAYOUT
    if not os.path.lexists(path):
        return release.verify(paths.root, full=full)
    return verify_layout(paths, release.read_json(paths.safe(path)), full, skcm=skcm)


def status(root=ROOT):
    paths = release.Paths(root)
    result = release.status(paths.root)
    path = paths.root / LAYOUT
    if not os.path.lexists(path):
        return result
    layout = release.read_json(paths.safe(path))
    if layout['schema'] != SCHEMA or layout['status'] != 'complete' or layout['task_folders'] != TASK_FOLDERS:
        raise RuntimeError('Invalid LODO layout receipt')
    details = {**result, 'layout_transaction': layout['transaction'], 'task_folders': TASK_FOLDERS}
    current = paths.root / 'provenance/skcm_publication.json'
    if current.exists():
        skcm = release.read_json(paths.safe(current))
        details['active_skcm_pfs'] = {'run': skcm['run'], **skcm['counts']}
    return details


def preview(root=ROOT):
    paths = release.Paths(root)
    if os.path.lexists(paths.root / LAYOUT):
        return {**status(root), 'action': 'already_relocated'}
    for original, target in TASK_FOLDERS.items():
        if not paths.safe(paths.root / original).is_dir() or os.path.lexists(paths.root / target):
            raise RuntimeError('Unsafe LODO directory rename: ' + original)
    manifest, _, base = read_base(paths)
    originals = original_records(paths, manifest)
    return {
        'action': 'relocate_lodo',
        'task_folders': TASK_FOLDERS,
        'units_to_move': sum(unit['job']['task'] in TASK_FOLDERS for unit in manifest['units']),
        'browse_links_to_move': sum(Path(link['path']).parts[0] in TASK_FOLDERS
                                    for link in manifest['browse']['links']),
        'base_documents': base,
        'presentation_files': [str(relative) for relative in originals],
    }


@consolidate.exclusive
def apply(root=ROOT, full=False):
    paths = release.Paths(root)
    plan = preview(paths.root)
    if plan['action'] == 'already_relocated':
        return verify(paths.root, full=full)
    consolidate.assert_idle(paths)
    manifest, _, records = read_base(paths)
    if records != plan['base_documents']:
        raise RuntimeError('The original release changed during preflight')
    release.verify_browse_links(paths, manifest)
    originals = original_records(paths, manifest)
    name = TRANSACTION_PREFIX + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    transaction = paths.root / 'workflow/.transactions' / name
    transaction.mkdir(parents=True)
    staged = transaction / 'publish'
    archived = archive_root(name)
    replacements = []
    for relative, record in originals.items():
        data = render(relative, (paths.root / relative).read_bytes(), paths.root.name)
        path = staged / task_path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        active = {**paths.record(path), 'path': paths.logical(paths.root / task_path(relative))}
        replacements.append({'original': record,
                             'archived': {**record, 'path': paths.logical(paths.root / archived / relative)},
                             'active': active})
    layout = {'schema': SCHEMA, 'status': 'complete', 'base_documents': records,
              'task_folders': TASK_FOLDERS, 'transaction': name, 'replacements': replacements}
    staged_layout = transaction / LAYOUT.name
    consolidate.atomic_json(staged_layout, layout)
    consolidate.assert_idle(paths)
    journal = consolidate.Journal(paths, transaction)
    try:
        journal.value['status'] = 'moving'
        journal.save()
        for original, target in TASK_FOLDERS.items():
            journal.move(paths.root / original, paths.root / target)
        for relative in originals:
            active = task_path(relative)
            journal.move(paths.root / active, paths.root / archived / relative)
            journal.move(staged / active, paths.root / active)
        result = verify_layout(paths, layout, full)
        journal.move(staged_layout, paths.root / LAYOUT)
        journal.value['status'] = 'complete'
        journal.save()
        return result
    except BaseException:
        consolidate.rollback(transaction, paths.root)
        raise


@consolidate.exclusive
def rollback(root, transaction):
    paths = release.Paths(root)
    if (paths.root / 'provenance/skcm_publication.json').exists():
        raise RuntimeError('The active expanded SKCM publication uses the LODO release layout')
    transaction = paths.safe(transaction)
    archive_root(transaction.name)
    consolidate.assert_idle(paths)
    return consolidate.rollback(transaction, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--dry-run', action='store_true')
    action.add_argument('--apply', action='store_true')
    action.add_argument('--verify', action='store_true')
    action.add_argument('--rollback', type=Path, metavar='TRANSACTION')
    parser.add_argument('--full', action='store_true', help='Also hash the large original model artifacts')
    args = parser.parse_args()
    if args.apply:
        result = apply(full=args.full)
    elif args.verify:
        result = verify(full=args.full)
    elif args.rollback is not None:
        result = rollback(ROOT, args.rollback)
    else:
        result = preview()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
