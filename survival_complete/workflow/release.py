"""Verify a relocated release without rewriting historical execution receipts."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import os

SCHEMA = 'm1000_survival_consolidation_v1'
TASKS = ('tcga', 'breast', 'colon', 'soft_tissue_sarcoma', 'melanoma')
SMALL_BYTES = 8 * 1024**2
ALWAYS_HASH = {'.json', '.png', '.pdf', '.html', '.py', '.R', '.sh', '.md', '.txt'}


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


class Paths:
    def __init__(self, root, mappings=()):
        self.root = Path(os.path.abspath(root))
        self.package = self.root.parent
        self.workspace = self.package.parent.parent
        self.safe(self.root)
        self.mappings = sorted(mappings, key=lambda x: len(x['old']), reverse=True)
        if len({m['old'] for m in self.mappings}) != len(self.mappings):
            raise RuntimeError('Duplicate relocation source prefix')
        for mapping in self.mappings:
            if self.logical(mapping['old']) != mapping['old'] or self.logical(mapping['new']) != mapping['new']:
                raise RuntimeError('Noncanonical relocation prefix')

    def safe(self, path):
        path = Path(os.path.abspath(path))
        path.relative_to(self.workspace)
        for parent in (path, *path.parents):
            if parent.is_symlink():
                raise RuntimeError('Symlink is not an authenticated local artifact: ' + str(parent))
            if parent == self.workspace:
                break
        path.resolve().relative_to(self.workspace)
        return path

    def logical(self, path):
        path = Path(path)
        return os.path.relpath(self.safe(path if path.is_absolute() else self.package / path), self.package)

    def resolve(self, logical):
        logical = self.logical(logical)
        for item in self.mappings:
            if logical == item['old'] or logical.startswith(item['old'] + '/'):
                return self.safe(self.package / (item['new'] + logical[len(item['old']):]))
        return self.safe(self.package / logical)

    def record(self, path):
        path = self.safe(path)
        return {'path': self.logical(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)}


class Checker:
    def __init__(self, paths, full=False):
        self.paths, self.full = paths, full
        self.hash_cache = {}
        self.checked = set()
        self.unhashed = {}
        self.markers = set()
        self.active = set()

    def record(self, item, *, force=False, direct=False):
        if not isinstance(item, dict) or not {'path', 'bytes', 'sha256'} <= set(item):
            raise RuntimeError('Incomplete artifact record')
        path = self.paths.safe(self.paths.package / item['path']) if direct else self.paths.resolve(item['path'])
        if not path.is_file() or path.stat().st_size != item['bytes']:
            raise RuntimeError('Missing or resized artifact: ' + str(path))
        if not isinstance(item['sha256'], str) or len(item['sha256']) != 64:
            raise RuntimeError('Invalid artifact digest: ' + str(path))
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if force or self.full or stat.st_size <= SMALL_BYTES or path.suffix in ALWAYS_HASH or key in self.hash_cache:
            if key not in self.hash_cache:
                self.hash_cache[key] = sha256(path)
            if self.hash_cache[key] != item['sha256']:
                raise RuntimeError('Artifact SHA256 differs: ' + str(path))
            self.unhashed.pop(str(path), None)
        else:
            self.unhashed[str(path)] = stat.st_size
        self.checked.add(str(path))
        return path

    def marker(self, logical, code_identity, identity=None, *, expected_sha=None):
        path = self.paths.resolve(logical)
        if path in self.active:
            raise RuntimeError('Cyclic completion marker: ' + str(path))
        value = read_json(path)
        if (value.get('status') != 'complete' or value.get('code_identity') != code_identity
                or (identity is not None and value.get('identity') != identity)
                or not isinstance(value.get('identity'), str) or len(value['identity']) != 64):
            raise RuntimeError('Completion header/identity differs: ' + str(path))
        if expected_sha and sha256(path) != expected_sha:
            raise RuntimeError('Selected completion receipt changed: ' + str(path))
        if path in self.markers:
            return value
        artifacts = value.get('artifacts')
        if not isinstance(artifacts, list) or not artifacts:
            raise RuntimeError('Completion marker has no artifacts: ' + str(path))
        self.active.add(path)
        seen = set()
        for item in artifacts:
            child = self.record(item)
            if child in seen:
                raise RuntimeError('Duplicate completion artifact: ' + str(child))
            seen.add(child)
            if child.name == 'complete.json':
                self.marker(item['path'], code_identity)
        self.active.remove(path)
        self.markers.add(path)
        return value


def hashed_folders(root):
    tree = ast.parse((root / 'common/core.py').read_text())
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'code_identity'), None)
    candidates = []
    if function:
        for node in ast.walk(function):
            if isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
                values = [n.value for n in node.iter.elts if isinstance(n, ast.Constant) and isinstance(n.value, str)]
                if len(values) == len(node.iter.elts) and {'common', 'vendor', 'scripts', 'slurm'} <= set(values):
                    candidates.append(values)
    if len(candidates) != 1 or set(candidates[0]) - {'common', 'vendor', 'scripts', 'slurm', 'tests'}:
        raise RuntimeError('Unrecognized historical code-identity inventory: ' + str(root))
    return candidates[0]


def code_files(root, package, folders=None):
    paths = []
    for folder in hashed_folders(root) if folders is None else folders:
        paths += [p for p in (root / folder).rglob('*') if p.is_file() and p.suffix in {'.py', '.R', '.sh'}]
    paths += list((root / 'config').glob('*.json'))
    paths += list((package / 'Pretraining/M1000_128D_best_validation_step_558000/m1000').glob('*.py'))
    return sorted(set(paths))


def capture_origin(paths, logical_root, expected_code):
    root = paths.resolve(logical_root)
    folders = hashed_folders(root)
    records = [paths.record(p) for p in code_files(root, paths.package, folders)]
    actual = digest({item['path']: item['sha256'] for item in records})
    if actual != expected_code:
        raise RuntimeError('Original code seal differs: ' + logical_root)
    return {'logical_root': logical_root, 'code_identity': actual, 'code_files': records, 'hashed_folders': folders,
            'manifests': {name: paths.record(root / 'provenance' / (name + '.json'))
                          for name in ('staging', 'prepared', 'encoders')},
            'jobs': paths.record(root / 'config/jobs.json')}


def verify_origins(checker, origins):
    for name, origin in origins.items():
        records = origin['code_files']
        for item in records:
            checker.record(item, force=True)
        expected = {item['path']: item['sha256'] for item in records}
        if len(expected) != len(records) or digest(expected) != origin['code_identity']:
            raise RuntimeError('Original path-keyed code identity differs: ' + name)
        # Check additions/removals too, retaining the original logical path keys.
        original_root = origin['logical_root']
        physical_root = checker.paths.resolve(original_root)
        for folder in [*origin['hashed_folders'], 'config']:
            directory = checker.paths.resolve(original_root + '/' + folder)
            found = {original_root + '/' + folder + '/' + str(p.relative_to(directory))
                     for p in (directory.glob('*.json') if folder == 'config' else directory.rglob('*'))
                     if p.is_file() and (p.suffix == '.json' if folder == 'config' else p.suffix in {'.py', '.R', '.sh'})}
            wanted = {p for p in expected if p.startswith(original_root + '/' + folder + '/')}
            if found != wanted:
                raise RuntimeError('Original code inventory differs: ' + str(physical_root / folder))
        for record in origin['manifests'].values():
            checker.record(record, force=True)
        checker.record(origin['jobs'], force=True)


def verify_units(checker, manifest, *, relocated=True):
    units = manifest['units']
    if len(units) != 383 or len({u['job']['job_id'] for u in units}) != 383:
        raise RuntimeError('Expected exactly 383 unique selected units')
    heads, counts = 0, {}
    for unit in units:
        origin = manifest['origins'][unit['origin']]
        job = unit['job']
        identity = digest({'code': origin['code_identity'], 'job': job,
                           **{name: record['sha256'] for name, record in origin['manifests'].items()}})
        if identity != unit['source_job_identity']:
            raise RuntimeError('Original job identity cannot be reconstructed: ' + job['job_id'])
        marker = checker.marker(unit['old_directory'] + '/complete.json', origin['code_identity'], identity,
                                expected_sha=unit['source_completion_sha256'])
        if marker.get('job') != job:
            raise RuntimeError('Completed unit has a different scientific job: ' + job['job_id'])
        required_heads = len(job['heads']) * (5 if job['branch'] == 'tcga' else 1)
        if marker.get('head_fits') != required_heads:
            raise RuntimeError('Wrong completed head count: ' + job['job_id'])
        selected_dir = checker.paths.resolve(unit['old_directory'])
        canonical_dir = checker.paths.safe(checker.paths.package / unit['directory'])
        if relocated and selected_dir != canonical_dir:
            raise RuntimeError('Selected unit does not resolve to its canonical directory')
        for fold in (range(1, 6) if job['branch'] == 'tcga' else [0]):
            fit_base = selected_dir / 'fits' / f'fold_{fold}' if fold else selected_dir / 'fits'
            for head in job['heads']:
                meta = read_json(fit_base / head / 'fit_meta.json')
                if (meta.get('job') != job or meta.get('head') != head or meta.get('fold') != fold
                        or meta.get('test_outcomes_used_for_fitting') is not False
                        or meta.get('prediction_replay') is not True
                        or set(meta['train_ids']) & set(meta['test_ids'])):
                    raise RuntimeError('Selected fit metadata differs: ' + str(fit_base / head))
        counts[unit['origin']] = counts.get(unit['origin'], 0) + 1
        heads += required_heads
    if counts != manifest['expected_units'] or heads != 1644:
        raise RuntimeError('Selected source/head coverage differs')
    return heads


def read_csv(path):
    with Path(path).open(newline='') as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def verify_tables(checker, manifest):
    root = checker.paths.root
    units = {u['job']['job_id']: u for u in manifest['units']}
    fields, fits = read_csv(root / 'reports/fit_coverage.csv')
    original_fields, originals = read_csv(checker.paths.resolve(manifest['source_root'] + '/reports/fit_coverage.csv'))
    if fields != original_fields or len(fits) != 1644 or len(originals) != len(fits):
        raise RuntimeError('Canonical fit-coverage schema/count changed')
    actual = set()
    for row, original in zip(fits, originals):
        job = units[row['job_id']]['job']
        fold = int(row['fold'])
        base = units[row['job_id']]['directory'] + '/fits' + (f'/fold_{fold}' if fold else '')
        expected = {**original, 'fit_directory': base + '/' + row['head']}
        if row != expected:
            raise RuntimeError('Fit coverage changed beyond its approved path rebasing')
        key = (row['job_id'], row['head'], fold)
        if key in actual:
            raise RuntimeError('Duplicate canonical fit row')
        actual.add(key)
    wanted = {(u['job']['job_id'], h, f) for u in units.values() for h in u['job']['heads']
              for f in (range(1, 6) if u['job']['branch'] == 'tcga' else [0])}
    if actual != wanted:
        raise RuntimeError('Canonical head/fold identities differ')
    _, metrics = read_csv(root / 'reports/metrics.csv')
    keys = [(r['task'], r['cohort'], r['model'], r['route'], r['correction']) for r in metrics]
    if len(keys) != 1054 or len(set(keys)) != 1054 or any(r['model'] == 'raw_penalized_cox' for r in metrics):
        raise RuntimeError('Canonical metric-cell coverage differs or includes retired L2')
    for model in ('historical_glmnet_cox_alpha001', 'historical_glmnet_cox_bic_alpha05'):
        if sum(r['model'] == model for r in metrics) != 25:
            raise RuntimeError('Historical TCGA cancer coverage differs')


def verify_browse_links(paths, manifest, *, staging=None):
    links = manifest.get('browse', {}).get('links')
    if not isinstance(links, list) or not links:
        raise RuntimeError('Missing explicit cohort browsing link manifest')
    allowed = {u['directory']: 'directory' for u in manifest['units']}
    cancers = {u['job']['cancer'] for u in manifest['units'] if u.get('job', {}).get('branch') == 'tcga'}
    for unit in manifest['units']:
        job = unit.get('job', {})
        if job.get('family') == 'm1000' and job.get('branch') == 'external':
            allowed[unit['directory'] + '/scores/pseudo_tpm'] = 'directory'
            for head in job['heads']:
                allowed[unit['directory'] + '/scores/pseudo_tpm/' + head] = 'directory'
    for cancer in cancers:
        for base, folder in [('penalized_cox', 'glmnet_cox_results'),
                             ('penalized_cox_bic', 'glmnet_cox_results_en_BIC')]:
            allowed[paths.root.name + '/tcga/baselines/' + base + '/historical/' + folder
                    + '/' + cancer + '_glmnet_cox_predictions.csv'] = 'file'
    seen = set()
    for item in links:
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] not in TASKS:
            raise RuntimeError('Browse link is outside a cancer task')
        expected_folder = 'by_cancer' if relative.parts[0] == 'tcga' else 'by_cohort'
        if len(relative.parts) < 5 or relative.parts[1:3] != ('outputs', expected_folder):
            raise RuntimeError('Browse link is outside the declared cohort-view roots')
        if str(relative) in seen:
            raise RuntimeError('Duplicate declared browse link')
        seen.add(str(relative))
        canonical = paths.root / relative
        paths.safe(canonical.parent)
        target_text = item['target']
        if not isinstance(target_text, str) or Path(target_text).is_absolute():
            raise RuntimeError('Browse links must use relative link text')
        target = paths.safe(canonical.parent / target_text)
        if (item['canonical_target'] not in allowed or target != paths.package / item['canonical_target']):
            raise RuntimeError('Browse link does not identify an accepted canonical unit')
        link = (Path(staging) if staging else paths.root) / relative
        paths.safe(link.parent)
        if not link.is_symlink() or os.readlink(link) != target_text:
            raise RuntimeError('Declared browse link changed: ' + str(link))
        if staging is None and not (target.is_file() if allowed[item['canonical_target']] == 'file' else target.is_dir()):
            raise RuntimeError('Browse link target is missing: ' + str(target))
    if staging is not None:
        actual = {str(p.relative_to(staging)) for p in Path(staging).rglob('*') if p.is_symlink()}
        if actual != seen:
            raise RuntimeError('Undeclared staged browse symlink')


def status(root):
    root = Path(root)
    path = root / 'provenance/consolidation.json'
    if not path.exists():
        return {'status': 'not_consolidated', 'root': str(root), 'verification_performed': False}
    manifest = read_json(path)
    result = read_json(root / 'provenance/release.json') if (root / 'provenance/release.json').exists() else {}
    return {'status': result.get('status', 'incomplete'), 'root': str(root), 'schema': manifest.get('schema'),
            'units': len(manifest.get('units', [])), 'heads': result.get('new_final_heads'),
            'metric_cells': result.get('metric_cells'), 'paper_ready': result.get('paper_ready', False),
            'verification_performed': False, 'transaction': manifest.get('transaction')}


def verify(root, full=False, *, manifest=None, release_document=None, _checker=None):
    root = Path(root)
    manifest = read_json(root / 'provenance/consolidation.json') if manifest is None else manifest
    result = read_json(root / 'provenance/release.json') if release_document is None else release_document
    if (manifest.get('schema') != SCHEMA or manifest.get('status') != 'complete'
            or result.get('status') != 'complete' or result.get('scope') != 'execution_collection_only'
            or result.get('paper_ready') is not False or result.get('new_final_heads') != 1644
            or result.get('metric_cells') != 1054 or result.get('historical_cox_folds_reused') != 250
            or result.get('historical_cox_refits') != 0 or result.get('raw_L2_used_in_main_results') is not False):
        raise RuntimeError('Missing or incompatible consolidated release attestation')
    paths = Paths(root, manifest['relocations'])
    checker = Checker(paths, full) if _checker is None else _checker
    checker.paths = paths
    checker.unhashed.clear()
    for record in manifest['protected_files']:
        checker.record(record, force=True, direct=True)
    for record in manifest.get('snapshot_files', []):
        checker.record(record, force=True)
    for record in manifest['publication_tool_files']:
        checker.record(record, force=True, direct=True)
    if result.get('publication_code_identity') != digest({r['path']: r['sha256'] for r in manifest['publication_tool_files']}):
        raise RuntimeError('Publication-tool identity differs')
    if result['files'] != sorted(manifest['publication_files'], key=lambda x: x['path']):
        raise RuntimeError('Publication inventory differs from the verified staging inventory')
    verify_origins(checker, manifest['origins'])
    # The snapshot authenticates the originally executed code.
    capture_origin(Paths(root), root.name, manifest['origins']['original']['code_identity'])
    old_release = read_json(checker.record(manifest['source_release'], force=True))
    if old_release != manifest['source_release_attestation']:
        raise RuntimeError('Original release attestation changed')
    if result.get('original_release') != manifest['source_release']:
        raise RuntimeError('Canonical release does not identify its original attestation')
    for record in old_release['files']:
        checker.record(record, force=True)
    for origin in manifest['origins'].values():
        for record in origin['manifests'].values():
            value = read_json(paths.resolve(record['path']))
            for item in value.get('files', []) + value.get('export_files', []):
                checker.record(item)
    verify_units(checker, manifest)
    for item in manifest.get('archived_completion_markers', []):
        checker.marker(item['path'], item['code_identity'], expected_sha=item['sha256'])
    for item in result['files']:
        checker.record(item, force=True, direct=True)
    for entry in manifest['published_files']:
        old = checker.record(entry['source'], force=True)
        new = checker.record(entry['destination'], force=True, direct=True)
        if not entry.get('fit_coverage_rebased') and (old.stat().st_size != new.stat().st_size
                or entry['source']['sha256'] != entry['destination']['sha256']):
            raise RuntimeError('Published artifact is not an exact source copy')
    verify_tables(checker, manifest)
    verify_browse_links(paths, manifest)
    if result.get('consolidation_manifest_sha256') and manifest is not None:
        on_disk = root / 'provenance/consolidation.json'
        if on_disk.exists() and sha256(on_disk) != result['consolidation_manifest_sha256']:
            raise RuntimeError('Consolidation manifest changed')
    return {'status': 'verified', 'units': 383, 'heads': 1644, 'metric_cells': 1054,
            'historical_cox_folds_reused': 250, 'paper_ready': False, 'full_hash_verification': bool(full),
            'artifact_files_checked': len(checker.checked), 'completion_markers_checked': len(checker.markers),
            'large_artifact_files_not_hashed': len(checker.unhashed),
            'large_artifact_bytes_not_hashed': sum(checker.unhashed.values())}
