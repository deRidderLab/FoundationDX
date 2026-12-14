"""Study-owned files, atomic publication, and immutable source fingerprints."""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
PYTHON = sys.executable
DATA = REPO / 'fdx_pretraining_study/prepared'


def read_json(path):
    return json.loads(Path(path).read_text())


def config():
    return read_json(ROOT / 'config.json')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    if not expected or sha256(path) != expected:
        raise ValueError(f'Source checksum mismatch: {path}')
    return Path(path)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    import numpy as np
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch(path, payload):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    torch.save(payload, tmp)
    with tmp.open('rb') as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def locked(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def code_hash(names):
    return digest({name: sha256(ROOT / name) for name in names})


def scientific_dependencies():
    return [REPO / name for name in [
        'fdx_1000epoch_lr1e-4/vendor/model.py', 'fdx_1000epoch_lr1e-4/vendor/train_core.py',
        'fdx_pretraining_study/common.py', 'fdx_pretraining_study/config.json',
        'fdx_pretraining_study/model.py', 'fdx_pretraining_study/engine.py',
        'fdx_pretraining_study/data.py', 'fdx_pretraining_study/masks.py',
        'fdx_attention_study/common.py', 'fdx_attention_study/config.json',
        'fdx_attention_study/model.py', 'fdx_attention_study/engine.py',
        'fdx_attention_study/backbones.py', 'fdx_attention_study/pooling/model.py', 'fdx_probes/common.py']]


def dependency_hash():
    return digest({str(path.relative_to(REPO)): sha256(path) for path in scientific_dependencies()})


def probe_method_signature():
    return digest({'schema':'annotated_collection_retrieval_v5',
                   'code': code_hash(['probes.py', 'math.py', 'prepare.py', 'pathways.py','statistics.py']),
                   'dependencies': dependency_hash(), 'method': config()['probe']})


def probe2_method_signature():
    """The unchanged COAD endpoint has provenance independent of pathway scoring."""
    import inspect
    from .math import cosine_from_gram, token_grams, class_pairs
    from .probes import reference_mean, load_encoder, token_state_hash
    functions=[cosine_from_gram,token_grams,class_pairs,reference_mean,load_encoder,token_state_hash]
    cfg=config()['probe']
    return digest({'schema':'full_token_coad_v4', 'functions':{f.__name__:inspect.getsource(f) for f in functions},
                   'model':sha256(ROOT/'models.py'),'dependencies':dependency_hash(),
                   'method':{key:cfg[key] for key in ['norm_threshold','kernel_chunk','reference_profiles','cohort_seed']},
                   'dtype':'FP32 encode / FP64 geometry; TF32 off; eval; batch 1',
                   'token_representation':'all 19205 genes; final context encoder tokens before PMA'})


def training_signature(arm):
    cfg = config()
    return digest({'arm': cfg['arms'][arm], 'model': cfg['model_config'], 'training': cfg['training'],
                   'loss': cfg['loss'], 'seed': cfg['seed'],
                   'code': code_hash(['models.py', 'masks.py', 'train.py']),
                   'dependencies': dependency_hash(),
                   'data': read_json(DATA / 'data.json')})


def storage_guard():
    used = int(subprocess.check_output(['du', '-s', '-B1', str(ROOT)], text=True, timeout=30).split()[0])
    if used > config()['resources']['storage_cap_gib'] * 1024**3:
        raise RuntimeError('New study storage cap exceeded; preserve files and stop')
    return used


def freeze():
    files = [ROOT / 'config.json', *ROOT.glob('*.py'), *ROOT.glob('*.sbatch'), *ROOT.glob('docs/probe_*.md'),
             ROOT/'docs/gene_token_cosine_inhibitory_regulation.md']
    sources = [DATA / n for n in ['gene_names.txt', 'preprocessing.json', 'train_val_split.json', 'data.json']]
    sources += [REPO / 'fdx_attention_study/biology/prepared/programs.json',
                REPO / 'fdx_attention_study/biology/prepared/programs.npz', REPO / 'fdx_tcga_probes/prepared/data_quality.json']
    sources += [REPO / config()['probe']['kegg_source']]
    sources += scientific_dependencies() + [ROOT / 'prepared/receipt.json',
                REPO / 'fdx_tcga_probes/TCGA.annot.xlsx', REPO / 'fdx_tcga_probes/workbook.py']
    sources += [ROOT/'science_protocol.json',ROOT/'node_runtime.json',
                ROOT/'prepared/bootstrap.json',ROOT/'prepared/bootstrap.npz',
                ROOT/'report_app/src/content/report/ReportContent.jsx',ROOT/'report_app/src/content/report/report.css']
    files += list((ROOT/'tests').glob('*.py'))
    manifest = {'name': config()['name'], 'config': config(), 'created_at': time.time(),
                'files': {str(p): sha256(p) for p in files + sources}}
    path = ROOT / 'protocol.json'
    if path.exists():
        prior = read_json(path)
        if prior['files'] != manifest['files']:
            raise ValueError('Frozen protocol changed; record and review the revision before resuming')
        return prior
    atomic_json(path, manifest)
    return manifest


def science_files():
    files = [ROOT/name for name in ['config.json','models.py','masks.py','train.py','probes.py',
                                  'math.py','prepare.py','pathways.py','docs/probe_01_pathway_neighbors.md',
                                  'docs/probe_02_coad_distances.md','docs/gene_token_cosine_inhibitory_regulation.md','prepared/receipt.json']]
    files += scientific_dependencies()
    files += [DATA/name for name in ['data.json','gene_names.txt','preprocessing.json','train_val_split.json']]
    files += [REPO/'fdx_tcga_probes/registry.json',REPO/'fdx_tcga_probes/prepared/data_quality.json',
              REPO/'fdx_tcga_probes/TCGA.annot.xlsx',REPO/'fdx_tcga_probes/workbook.py',
              REPO/config()['probe']['kegg_source'],
              REPO/'fdx_attention_study/biology/prepared/programs.npz',
              REPO/'fdx_attention_study/biology/prepared/programs.json']
    return files


def freeze_science():
    files={str(p):sha256(p) for p in science_files()}; path=ROOT/'science_protocol.json'
    if path.exists():
        prior=read_json(path)
        if prior['files']!=files: raise ValueError('Scientific protocol changed after it was frozen')
        return prior
    manifest={'schema':'fdx_axis_scientific_protocol_v5','files':files,'created_at':time.time(),'config':config()}
    atomic_json(path,manifest); return manifest


def verify_protocol(science=False):
    manifest = read_json(ROOT / ('science_protocol.json' if science else 'protocol.json'))
    for path, checksum in manifest['files'].items():
        checked(path, checksum)
    return manifest
