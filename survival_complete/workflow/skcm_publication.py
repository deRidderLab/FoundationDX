#!/usr/bin/env python3
"""Publish verified SKCM results beside the other TCGA cancers, with rollback."""

import argparse
import csv
from datetime import datetime, timezone
import gzip
import os
from pathlib import Path
import re
import shutil

import consolidate
import release
import skcm_design as design


RECEIPT = Path('provenance/skcm_publication.json')
COLLECTION = Path('provenance/verified_collection.json')
STAGE = Path('publication_staging')
FILES = (*design.REPLACED_FILES, *design.NEW_FILES)
PREFIX = 'skcm_pfs_'


def is_skcm_link(link):
    return Path(link['path']).parent == design.SKCM_VIEW


def read_collection(paths, run, checker):
    from benchmark import check_seal

    run = paths.safe(run)
    run.relative_to(paths.root / 'runs')
    if run.parent != paths.root / 'runs':
        raise RuntimeError('SKCM publication requires a direct sealed run')
    receipt = paths.record(run / COLLECTION)
    value = release.read_json(run / COLLECTION)
    identity = check_seal(run)
    counts = value['counts']
    if (value['run_id'] != run.name or value['status'] != 'verified' or value['design'] != design.DESIGN
            or value['code_identity'] != identity or not value['saved_prediction_metrics_replayed']
            or any(counts[key] != want for key, want in [('jobs', 5), ('new_final_heads', 50), ('metric_cells', 10)])
            or counts['predictions'] != counts['patients'] * 10):
        raise RuntimeError('Incomplete or incompatible expanded SKCM collection')
    staged = {paths.logical(run / STAGE / name): name for name in FILES}
    if {item['path'] for item in value['files']} != set(staged) or len(value['files']) != len(FILES):
        raise RuntimeError('SKCM staged file inventory differs')
    active = {}
    for item in value['files']:
        checker.record(item, force=True, direct=True)
        relative = staged[item['path']]
        active[relative] = {'path': paths.logical(paths.root / relative),
                            'bytes': item['bytes'], 'sha256': item['sha256']}
    expected_inputs = {paths.logical(run / 'provenance' / name) for name in
                       ('prepared.json', 'staging.json', 'cpu_gate.json', 'skcm_glmnet_runtime.json')}
    if {item['path'] for item in value['inputs']} != expected_inputs or len(value['inputs']) != len(expected_inputs):
        raise RuntimeError('SKCM collection input attestations differ')
    for item in value['inputs']:
        checker.record(item, force=True, direct=True)
    prepared = release.read_json(run / 'provenance/prepared.json')
    derived = {paths.logical(run / design.SCOPED_INPUT / name) for name in (
        'm1000.npy', 'native.npy', 'linear.npy', 'm1000_genes.json', 'native_genes.json', 'linear_genes.json',
        'labels.csv', 'samples.csv', 'fold_assignments.csv', 'cohort_audit.json')}
    if (prepared['code_identity'] != identity or prepared['counts'] != counts
            or {item['path'] for item in prepared['derived_inputs']} != derived
            or len(prepared['derived_inputs']) != len(derived)):
        raise RuntimeError('Prepared expanded SKCM cohort inventory differs')
    for item in prepared['derived_inputs']:
        checker.record(item, direct=True)
    jobs = [unit['job'] for unit in value['units']]
    if jobs != design.jobs_for(jobs):
        raise RuntimeError('SKCM collection contains an unexpected training job')
    targets = {}
    for unit in value['units']:
        job = unit['job']
        expected = run / 'tcga/outputs' / job['job_id'] / 'complete.json'
        completion = checker.record(unit['completion'], force=True, direct=True)
        if completion != expected:
            raise RuntimeError('SKCM job receipt is outside the sealed run')
        marker = checker.marker(unit['completion']['path'], value['code_identity'],
                                expected_sha=unit['completion']['sha256'])
        if marker.get('job') != job or marker.get('head_fits') != 5 * len(job['heads']):
            raise RuntimeError('Incomplete SKCM trained heads')
        alias = design.browse_alias(job['family'], job['state'])
        targets[design.SKCM_VIEW / alias] = expected.parent
    return receipt, value, active, targets


def checked_links(paths, entries, targets, view):
    if len(entries) != len(targets) or {Path(item['path']) for item in entries} != set(targets):
        raise RuntimeError('Invalid SKCM browsing link inventory')
    for item in entries:
        relative = Path(item['path'])
        link = paths.root / relative
        paths.safe(link.parent)
        absolute = targets[relative]
        if (not link.is_symlink() or os.readlink(link) != item['target']
                or Path(item['target']).is_absolute()
                or paths.safe(link.parent / item['target']) != absolute
                or not absolute.exists() or paths.logical(absolute) != item['canonical_target']):
            raise RuntimeError(f'Changed or unsafe SKCM browsing link: {relative}')
    if {path.relative_to(paths.root) for path in (paths.root / view).iterdir() if path.is_symlink()} != set(targets):
        raise RuntimeError(f'Unexpected symlinks in {view}')


def archive_path(transaction):
    if not re.fullmatch(r'skcm_pfs_[0-9TZ]+', transaction):
        raise RuntimeError('Invalid SKCM publication transaction ID')
    return Path('archive/presentations') / transaction


def project(paths, manifest, attestation, document, checker):
    if document.get('status') != 'complete' or document.get('design') != design.DESIGN:
        raise RuntimeError('Invalid active SKCM publication')
    archived = archive_path(document['transaction'])
    run = paths.safe(paths.package / document['run'])
    receipt, collection, active, targets = read_collection(paths, run, checker)
    if (receipt != document['collection'] or document['counts'] != collection['counts']
            or document['active_files'] != [active[name] for name in FILES]):
        raise RuntimeError('TCGA publication does not bind its verified SKCM outputs')
    original = {item['path']: item for item in manifest['publication_files']}
    replacements = {}
    for relative in design.REPLACED_FILES:
        logical = paths.logical(paths.root / relative)
        replacements[logical] = {**original[logical], 'path': paths.logical(paths.root / archived / relative)}
    if document['archived_files'] != list(replacements.values()):
        raise RuntimeError('SKCM archive does not reproduce the original release records')
    for item in (*document['archived_files'], *document['active_files']):
        checker.record(item, force=True, direct=True)
    old_links = [item for item in manifest['browse']['links'] if is_skcm_link(item)]
    if old_links != document['original_links']:
        raise RuntimeError('Original primary-only SKCM link identity changed')
    old_targets = {archived / item['path']: paths.safe(paths.package / item['canonical_target'])
                   for item in old_links}
    checked_links(paths, document['archived_links'], old_targets, archived / design.SKCM_VIEW)
    checked_links(paths, document['active_links'], targets, design.SKCM_VIEW)

    def destination(item):
        return replacements.get(item['path'], item)

    publications = [destination(item) for item in manifest['publication_files']]
    projected = {**manifest, 'publication_files': publications,
        'published_files': [{**item, 'destination': destination(item['destination'])}
                            for item in manifest['published_files']],
        'browse': {**manifest['browse'],
                   'links': [item for item in manifest['browse']['links'] if not is_skcm_link(item)]}}
    return projected, {**attestation, 'files': sorted(publications, key=lambda item: item['path'])}


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def verify_merge(original, replacement, scoped):
    columns, prev = rows(original)
    schema, merged = rows(replacement)
    subset, skcm = rows(scoped)
    if (columns != schema or schema != subset
            or [row for row in merged if row['cohort'] != 'TCGA_SKCM']
               != [row for row in prev if row['cohort'] != 'TCGA_SKCM']
            or [row for row in merged if row['cohort'] == 'TCGA_SKCM'] != skcm):
        raise RuntimeError(f'Changed non-SKCM rows or mismatched SKCM replacement: {replacement}')


def make_links(paths, staged, targets):
    links = []
    for relative, target in targets.items():
        link = staged / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        text = os.path.relpath(target, (paths.root / relative).parent)
        link.symlink_to(text)
        links.append({'path': str(relative), 'canonical_target': paths.logical(target), 'target': text})
    return links


@consolidate.exclusive
def publish(root, run):
    import lodo_layout

    paths = release.Paths(root)
    transaction_root = paths.safe(paths.root / 'workflow/.transactions')
    current = paths.safe(paths.root / RECEIPT)
    for transaction in sorted(transaction_root.glob(f'{PREFIX}*')):
        journal = transaction / 'journal.json'
        if journal.is_file() and release.read_json(journal).get('status') == 'moving' and not current.exists():
            consolidate.rollback(transaction, paths.root)
    if current.exists():
        document = release.read_json(current)
        if document['run'] != paths.logical(run):
            raise RuntimeError('A different expanded SKCM run is already active')
        lodo_layout.verify(paths.root)
        archive_path(document['transaction'])
        journal_path = transaction_root / document['transaction'] / 'journal.json'
        journal = release.read_json(paths.safe(journal_path))
        if journal.get('status') == 'moving':
            for move in journal['moves']:
                move['status'] = 'done'
            journal['status'] = 'complete'
            consolidate.atomic_json(journal_path, journal)
        return document
    lodo_layout.verify(paths.root)
    checker = release.Checker(paths)
    receipt, collection, active, targets = read_collection(paths, run, checker)
    manifest, _, _ = lodo_layout.read_base(paths)
    original = {item['path']: item for item in manifest['publication_files']}
    old_links = [item for item in manifest['browse']['links'] if is_skcm_link(item)]
    if len(old_links) != 6:
        raise RuntimeError('Incomplete primary-only SKCM link inventory')
    for name in ('metrics.csv', 'predictions.csv.gz'):
        relative = Path('tcga/results') / name
        verify_merge(paths.root / relative, run / STAGE / relative, run / STAGE / design.SKCM_VIEW / name)
    name = PREFIX + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    transaction = transaction_root / name
    transaction.mkdir(parents=True)
    staged = transaction / 'install'
    archived = archive_path(name)
    for relative in FILES:
        (staged / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / STAGE / relative, staged / relative)
    new_links = make_links(paths, staged, targets)
    archived_links = make_links(paths, staged, {archived / item['path']: paths.safe(
        paths.package / item['canonical_target']) for item in old_links})
    document = {'status': 'complete', 'design': design.DESIGN, 'transaction': name,
        'run': paths.logical(run), 'collection': receipt, 'counts': collection['counts'],
        'active_files': [active[relative] for relative in FILES], 'active_links': new_links,
        'original_links': old_links, 'archived_links': archived_links,
        'archived_files': [{**original[paths.logical(paths.root / relative)],
                            'path': paths.logical(paths.root / archived / relative)}
                           for relative in design.REPLACED_FILES]}
    staged_receipt = transaction / RECEIPT.name
    consolidate.atomic_json(staged_receipt, document)
    journal = consolidate.Journal(paths, transaction)
    try:
        journal.value['status'] = 'moving'
        journal.save()
        for item in old_links:
            relative = Path(item['path'])
            journal.move(paths.root / relative, transaction / 'old_links' / relative.name, link=True)
        for relative in design.REPLACED_FILES:
            journal.move(paths.root / relative, paths.root / archived / relative)
        for relative in FILES:
            journal.move(staged / relative, paths.root / relative)
        for item in (*new_links, *archived_links):
            relative = Path(item['path'])
            journal.move(staged / relative, paths.root / relative, link=True)
        try:
            lodo_layout.verify(paths.root, skcm=document)
        except Exception as error:
            raise RuntimeError('Installed SKCM results failed verification') from error
        journal.move(staged_receipt, current)
        journal.value['status'] = 'complete'
        journal.save()
    except BaseException:
        consolidate.rollback(transaction, paths.root)
        raise
    return document


def main():
    from benchmark import ROOT, check_seal, run_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    run = run_directory(parser.parse_args().run_id)
    check_seal(run)
    document = publish(ROOT, run)
    print(f'Published expanded SKCM PFS for {document["counts"]["patients"]} patients in {run.name}')


if __name__ == '__main__':
    main()
