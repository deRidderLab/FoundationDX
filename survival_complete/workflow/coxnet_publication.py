"""Authenticate the active fixed Coxnet views alongside the sealed benchmark."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


DESTINATION = Path('reports/coxnet_fixed')
ACTIVE = Path('provenance/active_raw_cox.json')
SCHEMA = 'm1000_fixed_coxnet_release_v1'
COUNTS = {'fits': 172, 'tcga_folds': 125, 'metric_cells': 108}


def read(path):
    return json.loads(path.read_text())


def checked_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Invalid publication path: {relative}')
    path = root / relative
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise ValueError(f'Publication path must be a regular package artifact: {parent}')
        if parent == root:
            break
    return path


def record(path, root):
    with path.open('rb') as handle:
        return {'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                'sha256': hashlib.file_digest(handle, 'sha256').hexdigest()}


def check_record(item, root, *, full=True):
    path = checked_path(root, item['path'])
    if (not path.is_file() or path.stat().st_size != item['bytes']
            or (full and record(path, root) != item)):
        raise RuntimeError(f'Fixed Coxnet publication artifact differs: {path}')
    return path


def write_json(path, data):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}-')
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(data, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write('\n')
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def verify_views(directory):
    release = read(checked_path(directory, 'release.json'))
    if (release['schema'] != SCHEMA or release['status'] != 'complete'
            or release['primary_model'] != 'raw_coxnet_fixed'
            or any(release['counts'][key] != wanted for key, wanted in COUNTS.items())):
        raise RuntimeError('Invalid fixed Coxnet publication manifest')
    registered = {item['path'] for item in release['files']}
    material = {path.relative_to(directory).as_posix() for path in directory.rglob('*')
                if path.is_symlink() or path.is_file()}
    if (len(registered) != len(release['files']) or material != registered | {'release.json'}
            or not {'index.html', 'metrics.csv', 'predictions.csv.gz', 'fit_coverage.csv'} <= registered):
        raise RuntimeError('Fixed Coxnet view inventory differs')
    for item in release['files']:
        check_record(item, directory)
    return release


def active(root, *, verify=False, full=False):
    pointer = checked_path(root, ACTIVE)
    if not pointer.exists():
        return None
    published = read(pointer)
    expected = [DESTINATION / 'index.html', DESTINATION / 'release.json']
    if ([Path(published['index']), Path(published['publication']['path'])] != expected
            or published['schema'] != SCHEMA or published['primary_model'] != 'raw_coxnet_fixed'):
        raise RuntimeError('Invalid primary Coxnet result pointer')
    if verify:
        receipt = check_record(published['publication'], root)
        release = verify_views(receipt.parent)
        run = checked_path(root, release['run'])
        if run.parent != root / 'runs' or published['run'] != release['run'] or published['counts'] != release['counts']:
            raise RuntimeError('Fixed Coxnet publication run differs')
        run_release = read(checked_path(run, 'provenance/release.json'))
        if run_release != published:
            raise RuntimeError('Fixed Coxnet publication differs from its run receipt')
        check_record(release['input_records'], root)
        records = release['fit_receipts']
        if len(records) != COUNTS['fits'] or len({r['path'] for r in records}) != len(records):
            raise RuntimeError('Incomplete fixed Coxnet fit receipts')
        for item in records:
            marker = check_record(item, root)
            marker.relative_to(run)
            fit = read(marker)
            if fit['status'] != 'complete' or fit['code_identity'] != release['launch_identity']:
                raise RuntimeError(f'Incompatible fixed Coxnet fit receipt: {marker}')
            for item in fit['artifacts']:
                local_item = {key: item[key] for key in ('path', 'bytes', 'sha256')}
                local_item['path'] = Path(item['path']).relative_to(root.name).as_posix()
                path = check_record(local_item, root, full=full)
                if path.parent != marker.parent:
                    raise RuntimeError(f'Misplaced Coxnet fit artifact: {path}')
    return published
