"""Package-local artifacts, exact input receipts and resumable isolated runs."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import random
import tempfile
from . import skcm_design

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[2]
WORKSPACE = PACKAGE.parents[1]
DATA = PACKAGE / 'Datasets'
SHARED = PACKAGE / 'survival_complete'
TCGA_PREPARED = SHARED / 'tcga/prepared'
BUNDLE = PACKAGE / 'Pretraining/M1000_128D_best_validation_step_558000'
TASKS = ('tcga', 'breast', 'colon', 'soft_tissue_sarcoma', 'melanoma')


def read_json(path):
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=1)
def config():
    return read_json(ROOT / 'config/run.json')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def local(path):
    raw = Path(os.path.abspath(path))
    raw.relative_to(PACKAGE)
    for parent in [raw, *raw.parents]:
        if parent.is_symlink():
            raise RuntimeError(f'Runtime symlink is not a packaged artifact: {parent}')
        if parent == PACKAGE:
            break
    resolved = raw.resolve()
    resolved.relative_to(PACKAGE)
    return resolved


def resolve_asset(path):
    path = Path(path)
    return local(path if path.is_absolute() else PACKAGE / path)


def tcga_external(kind, cancer=None, filename=None):
    """The only data dependencies outside M1000: registered TCGA PFS inputs."""
    # Shared scientific configuration retains the canonical run-relative paths.
    base = (PACKAGE / 'survival_complete' / config()['external_tcga'][kind]).resolve()
    base.relative_to(WORKSPACE)
    path = base if kind == 'expression' else base / cancer / filename
    path.resolve().relative_to(WORKSPACE)
    for parent in [path, *path.parents]:
        if parent.is_symlink():
            raise RuntimeError(f'External TCGA source must be a regular local copy: {parent}')
        if parent == WORKSPACE:
            break
    return path


def readable(path):
    path = Path(os.path.abspath(path))
    if path.is_relative_to(PACKAGE):
        return local(path)
    allowed = {tcga_external('expression')}
    for cancer in config()['cancers']:
        for name in ('labels.csv', 'fold_assignments.csv', 'input_manifest.json'):
            allowed.add(tcga_external('inputs', cancer, name))
    if path.resolve() not in allowed:
        raise RuntimeError(f'Undeclared external runtime input: {path}')
    return path.resolve()


def atomic_json(path, value):
    path = local(path)
    path.relative_to(ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def record(path):
    path = readable(path)
    return {'path': os.path.relpath(path, PACKAGE), 'bytes': path.stat().st_size,
            'sha256': sha256(path), 'external_tcga': not path.is_relative_to(PACKAGE)}


def check_record(item):
    path = readable(PACKAGE / item['path'])
    if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
        raise RuntimeError(f'Artifact identity changed: {path}')
    return path


@lru_cache(maxsize=1)
def code_identity():
    return verify_launch_seal()['identity']


def verify_launch_seal():
    seal = read_json(local(ROOT / 'provenance/launch_seal.json'))
    files = seal.get('files')
    if not isinstance(files, dict) or not files or seal.get('identity') != digest(files):
        raise RuntimeError('Invalid immutable launch seal')
    for name, expected in files.items():
        path = local(ROOT / name)
        path.relative_to(ROOT)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError('Sealed runtime file changed: ' + name)
    required = {str(p.relative_to(ROOT))
                for folder in ('common', 'vendor', 'scripts', 'slurm', 'tests', 'config')
                for p in (ROOT / folder).rglob('*')
                if p.is_file() and p.suffix in {'.py', '.R', '.sh', '.json'}}
    if not required <= set(files):
        raise RuntimeError('Unsealed runtime/configuration files: ' + repr(sorted(required-set(files))))
    return seal


def job_identity(job):
    identity = {'code': code_identity(), 'job': job,
                'staging': sha256(ROOT / 'provenance/staging.json'),
                'prepared': sha256(ROOT / 'provenance/prepared.json'),
                'encoders': sha256(ROOT / 'provenance/encoders.json')}
    if config().get('design') == 'tcga-external' and job['correction'] != 'none':
        from .shared_combat import verify_job

        identity['shared_combat_receipt'] = sha256(verify_job(job))
    return digest(identity)


def complete(directory, identity, artifacts, **metadata):
    atomic_json(Path(directory) / 'complete.json', dict(status='complete', identity=identity,
                code_identity=code_identity(), artifacts=[record(p) for p in artifacts], **metadata))


def verify_marker(path, seen=None):
    path = local(path)
    seen = set() if seen is None else seen
    if path in seen:
        raise RuntimeError('Cyclic completion manifest')
    seen.add(path)
    result = read_json(path)
    if result.get('status') != 'complete' or result.get('code_identity') != code_identity():
        raise RuntimeError(f'Completion marker/code identity invalid: {path}')
    for item in result['artifacts']:
        target = check_record(item)
        if target.name == 'complete.json':
            verify_marker(target, seen)
    seen.remove(path)
    return result


def is_complete(directory, identity):
    path = Path(directory) / 'complete.json'
    if not path.exists():
        return False
    result = read_json(path)
    if result.get('identity') != identity:
        raise RuntimeError(f'Conflicting completed run; create a new version: {directory}')
    verify_marker(path)
    return True


@lru_cache(maxsize=1)
def input_inventory():
    items = read_json(ROOT / 'config/input_records.json')['files']
    if config().get('design') == skcm_design.DESIGN and (ROOT / 'provenance/prepared.json').is_file():
        items += read_json(ROOT / 'provenance/prepared.json')['derived_inputs']
    result = {}
    for item in items:
        key = str(readable(PACKAGE / item['path']))
        if key in result and result[key] != item:
            raise RuntimeError('Conflicting registered input records: ' + key)
        result[key] = item
    return result


@lru_cache(maxsize=1024)
def _checked(path, size, mtime, ctime):
    item = input_inventory().get(path)
    if item is None:
        raise RuntimeError(f'Unregistered runtime input: {path}')
    return check_record(item)


def verify_input(path):
    path = readable(path)
    stat = path.stat()
    return _checked(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def verify_cpu_gate():
    """Bind every fresh worker to its own sealed numerical and input gate."""
    verify_launch_seal()
    gate = read_json(local(ROOT / 'provenance/cpu_gate.json'))
    if gate.get('status') != 'passed' or gate.get('code_identity') != code_identity():
        raise RuntimeError('Missing current-code CPU numerical/input gate')
    records = gate.get('files')
    if not isinstance(records, list) or not records:
        raise RuntimeError('CPU gate has no authenticated artifact records')
    verified = set()
    for item in records:
        path = check_record(item)
        if path in verified:
            raise RuntimeError('Duplicate CPU-gate artifact record: ' + str(path))
        verified.add(path)
    required = {'provenance/prepared.json', 'provenance/staging.json', 'provenance/encoders.json',
                'config/input_records.json'}
    skcm = config().get('design') == skcm_design.DESIGN
    if skcm:
        required.add('provenance/skcm_glmnet_runtime.json')
    else:
        required.update(('config/numerical_contract.json', 'provenance/numerical_validation.json',
                         'reports/production_pipeline_smoke.json'))
    required = {local(ROOT / name) for name in required}
    if not required <= verified:
        raise RuntimeError('CPU gate does not bind all required local manifests')
    if not skcm and gate.get('strict_refit_strategy') != 'descending_lambda_prefix':
        raise RuntimeError('CPU gate does not bind the accepted strict refit')
    # The gate authenticates the manifest files, not every large input again.
    # Subsequent per-job checks must read those verified manifest versions.
    input_inventory.cache_clear()
    _checked.cache_clear()
    return gate


def require_slurm():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Cohort preparation, extraction and fitting require an approved Slurm allocation')


def require_cuda():
    require_slurm()
    import torch
    info = {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'device_count': torch.cuda.device_count(), 'cuda_available': torch.cuda.is_available()}
    print(json.dumps(info), flush=True)
    if not info['CUDA_VISIBLE_DEVICES'] or info['CUDA_VISIBLE_DEVICES'] == '-1' or not info['cuda_available']:
        raise RuntimeError('No Slurm-visible GPU for token-model work')
    return 'cuda'


def seed_everything(seed, deterministic_torch=True):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic_torch)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@lru_cache(maxsize=1)
def software_versions():
    import importlib.metadata
    import sys
    versions = {'python': sys.version, 'executable': sys.executable}
    for name in ('torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'jax', 'dm-haiku', 'torch-geometric'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    versions['thread_environment'] = {name: os.environ.get(name) for name in (
        'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG')}
    versions['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    return versions


def expected_fits():
    return sum(len(job['heads']) * (5 if job['branch'] == 'tcga' else 1)
               for job in read_json(ROOT / 'config/jobs.json'))


def output_directory(job):
    return ROOT / job['task'] / 'outputs' / job['job_id']


def cohort_input_directory(task, dataset_id, family):
    if (task, dataset_id, family) == ('soft_tissue_sarcoma', 'TCGA_SARC', 'm1000'):
        return local(DATA / task / dataset_id / 'm1000_canonical_v2')
    return local(DATA / task / dataset_id / ('m1000' if family == 'm1000' else 'native'))


def tcga_input_directory(cancer):
    if config().get('design') == skcm_design.DESIGN:
        if cancer != 'SKCM':
            raise ValueError('Expanded SKCM is a single-cancer design')
        return local(ROOT / skcm_design.SCOPED_INPUT)
    return TCGA_PREPARED / cancer


def historical_cox_root(bic=False):
    return local(SHARED / 'tcga/baselines' / ('penalized_cox_bic' if bic else 'penalized_cox'))


def authenticate_job_inputs(job):
    """Validate current data/weights BEFORE accepting any completed fit."""
    if job['branch'] == 'tcga':
        base = tcga_input_directory(job['cancer'])
        prefix = {'m1000': 'm1000', 'penalized_cox': 'linear'}.get(job['family'], 'native')
        paths = [base / f'{prefix}.npy', base / f'{prefix}_genes.json', base / 'samples.csv',
                 base / 'labels.csv', base / 'fold_assignments.csv']
        if config().get('design') != skcm_design.DESIGN:
            paths.append(tcga_external('expression'))
            paths += [tcga_external('inputs', job['cancer'], name)
                      for name in ('labels.csv', 'fold_assignments.csv', 'input_manifest.json')]
    else:
        paths = []
        for item in read_json(ROOT / 'config/datasets.json')['datasets']:
            if item['task'] != job['task']:
                continue
            base = cohort_input_directory(item['task'], item['dataset_id'], job['family'])
            paths += [base / name for name in ('expression.npy', 'samples.csv', 'genes.json', 'preprocessing.json')]
            paths.append(DATA / item['clinical'])
    if job['route'] == 'pseudo_tpm' or job.get('scoring_routes') == ['direct', 'pseudo_tpm_microarrays_only']:
        paths.append(DATA / 'references/archs4/sorted_training_tpm.npy')
    for path in paths:
        verify_input(path)
    encoders = read_json(ROOT / 'provenance/encoders.json')
    for item in encoders['export_files']:
        path = item['path']
        relevant = (job['family'] == 'm1000' and ('Pretraining/M1000_128D_' in path)) or (
            job['family'] in {'bulkrnabert', 'bulkformer'} and
            (f'Pretraining/{job["family"]}/' in path or 'Pretraining/autoencoders/gene_symbol/' in path))
        if relevant:
            verify_input(PACKAGE / path)


def authenticate_historical_cox():
    for bic in (False, True):
        base = historical_cox_root(bic)
        items = [item for path, item in input_inventory().items() if Path(path).is_relative_to(base)]
        if not items:
            raise RuntimeError('Historical Cox variant is unregistered: ' + str(base))
        for item in items:
            verify_input(PACKAGE / item['path'])
