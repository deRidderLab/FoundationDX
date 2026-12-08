"""Release verification for the random-projection survival results."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

if __package__:
    from .random_projection_design import COUNTS, MODEL, SCHEMA
else:
    from random_projection_design import COUNTS, MODEL, SCHEMA


DESTINATION = Path('reports/random_projection')
ACTIVE = Path('provenance/active_random_projection.json')


def checked_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Invalid random-projection publication path: {relative}')
    path = root / relative
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise ValueError(f'Expected a packaged artifact: {parent}')
        if parent == root:
            break
    return path


def read(path):
    return json.loads(path.read_text())


def record(path, root):
    with path.open('rb') as handle:
        return {'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                'sha256': hashlib.file_digest(handle, 'sha256').hexdigest()}


def check_record(item, root, *, full=True):
    path = checked_path(root, item['path'])
    if (not path.is_file() or path.stat().st_size != item['bytes']
            or (full and record(path, root)['sha256'] != item['sha256'])):
        raise RuntimeError(f'Random-projection artifact differs from its receipt: {path}')
    return path


def write_json(path, value):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}-')
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write('\n')
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def verify_views(directory):
    release = read(checked_path(directory, 'release.json'))
    if (release['schema'] != SCHEMA or release['status'] != 'complete' or release['model'] != MODEL
            or release['counts'] != COUNTS or len(release['fit_receipts']) != COUNTS['fits']):
        raise RuntimeError('Invalid random-projection publication manifest')
    registered = {item['path'] for item in release['files']}
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob('*')
              if path.is_file() or path.is_symlink()}
    required = {'index.html', 'predictions.csv.gz', 'metrics.csv', 'comparisons.csv', 'fit_coverage.csv'}
    if (len(registered) != len(release['files']) or actual != registered | {'release.json'}
            or not required <= registered):
        raise RuntimeError('Random-projection publication inventory differs')
    for item in release['files']:
        check_record(item, directory)
    return release


def verify_fits(root, run, release, full):
    def unit(item, *, from_package=False):
        if from_package:
            path = Path(item['path']).relative_to(root.name).as_posix()
            item = {**item, 'path': path}
        path = check_record(item, root, full=full or Path(item['path']).suffix == '.json')
        path.relative_to(run)
        return path

    markers = set()
    for item in release['fit_receipts']:
        marker = unit(item)
        if marker in markers:
            raise RuntimeError(f'Duplicate random-projection fit receipt: {marker}')
        markers.add(marker)
        fit = read(marker)
        if (fit['status'] != 'complete' or fit['code_identity'] != release['launch_identity']
                or fit['saved_head_and_scaler_replay'] is not True):
            raise RuntimeError(f'Invalid published random-projection fit: {marker}')
        for child in fit['artifacts']:
            path = unit(child, from_package=True)
            path.relative_to(marker.parent)
            if path.name == 'complete.json':
                head = read(path)
                if head['status'] != 'complete' or head['code_identity'] != fit['code_identity']:
                    raise RuntimeError(f'Invalid published bilinear head: {path}')
                for artifact in head['artifacts']:
                    if unit(artifact, from_package=True).parent != path.parent:
                        raise RuntimeError(f'Misplaced head artifact: {path}')


def active(root, *, verify=False, full=False):
    path = checked_path(root, ACTIVE)
    if not path.is_file():
        return None
    pointer = read(path)
    if (pointer['schema'] != SCHEMA or pointer['model'] != MODEL or pointer['counts'] != COUNTS
            or pointer['publication']['path'] != (DESTINATION / 'release.json').as_posix()
            or pointer['index'] != (DESTINATION / 'index.html').as_posix()):
        raise RuntimeError('Invalid active random-projection pointer')
    if verify:
        release = verify_views(check_record(pointer['publication'], root).parent)
        run = checked_path(root, pointer['run'])
        if (run.parent != root / 'runs' or release['run'] != pointer['run']
                or read(checked_path(run, 'provenance/release.json')) != pointer):
            raise RuntimeError('Active random-projection run differs from its receipt')
        for name in ('projection', 'genes', 'inputs', 'cpu_gate'):
            check_record(release[name], root).relative_to(run)
        verify_fits(root, run, release, full)
    return pointer
