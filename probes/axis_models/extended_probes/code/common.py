from __future__ import annotations
import csv
import contextlib
import gzip
import os
from pathlib import Path
import time
import socket
import uuid

from ..common import (ROOT, REPO, DATA, PYTHON, config as original_config, read_json,
                     sha256, checked, digest, atomic_json, atomic_npz, storage_guard)

HERE = Path(__file__).resolve().parent
BIO = REPO / 'fdx_attention_study/biology'
DEST = REPO / 'reports/fdx_probes_unified_2026-10-15'
COHORTS = ['LUAD', 'BRCA']
STEPS = [0, 1800, 3600, 7200, 18000, 36000]
SEED = 20261016
CORE = ['common.py','models.py','prepare.py','ssgsea.py','matching.py',
        'retrieval.py','extract.py','colleague.py','methods.md']


def method_identity():
    return digest({n: sha256(HERE/n) for n in CORE})


def verify():
    from ..common import verify_protocol
    verify_protocol(science=True)
    manifest = read_json(HERE/'protocol.json')
    if manifest['method_identity'] != method_identity():
        raise ValueError('Extended scientific method changed; record a revision before continuing')
    for name, value in manifest['assets'].items():
        checked(REPO/name, value)
    return manifest


def registry():
    return read_json(HERE/'registry.json')['available']


def record_for(arm, step):
    hits = [r for r in registry() if r['arm']==arm and r['step']==step]
    if len(hits)!=1: raise ValueError(f'Unregistered checkpoint: {arm}/{step}')
    return hits[0]


def folder_for(arm, step):
    return HERE/'results'/arm/f'step_{step:06d}'


def write_csv(path, rows):
    rows=list(rows); path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: raise ValueError(f'Empty export: {path}')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    temporary=path.with_name('.'+path.name+'.tmp')
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(temporary,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(temporary,path)


def csv_rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',newline='') as f: return list(csv.DictReader(f))


def receipt(folder, names, **metadata):
    folder=Path(folder)
    value=dict(metadata,method_identity=method_identity(),time=time.time(),
               files={n:sha256(folder/n) for n in names})
    atomic_json(folder/'done.json',value)
    return value


def completed(folder, check=True):
    folder=Path(folder);p=folder/'done.json'
    if not p.exists(): return False
    d=read_json(p)
    current=method_identity()
    compatible=read_json(HERE/'protocol.json').get('compatible_prior_methods',[]) if (HERE/'protocol.json').exists() else []
    if d['method_identity'] not in [current,*compatible]: raise ValueError(f'Stale result: {folder}')
    if check:
        for n,h in d['files'].items(): checked(folder/n,h)
    return d


@contextlib.contextmanager
def locked(path):
    """Atomic mkdir is shared across GPFS nodes; kernel flock is node-local here."""
    directory=Path(str(path)+'.held');directory.parent.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex
    while True:
        try:directory.mkdir();break
        except FileExistsError:time.sleep(1)
    owner=directory/'owner.json'
    atomic_json(owner,dict(token=token,host=socket.gethostname(),pid=os.getpid(),
                          job=os.environ.get('SLURM_JOB_ID'),created=time.time()))
    try:yield
    finally:
        if owner.exists() and read_json(owner)['token']==token:
            owner.unlink();directory.rmdir()


def progress(phase, **values):
    value=dict(phase=phase,time=time.time(),job=os.environ.get('SLURM_JOB_ID'),**values)
    if os.environ.get('SLURM_JOB_ID'):
        atomic_json(HERE/'status'/f"job_{os.environ['SLURM_JOB_ID']}.json",value)
    print(value,flush=True)
