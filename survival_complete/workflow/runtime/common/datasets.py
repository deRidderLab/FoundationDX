"""Load sealed prepared expression and outcome tables in their locked order."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ROOT, DATA, read_json, verify_input, require_slurm, cohort_input_directory, tcga_input_directory


def inventory(task=None):
    rows = read_json(ROOT / 'config/datasets.json')['datasets']
    return rows if task is None else [r for r in rows if r['task'] == task]


def labels(task):
    return pd.concat([pd.read_csv(verify_input(DATA / item['clinical']), dtype={'sample_id': str, 'patient_id': str})
                      for item in inventory(task)], ignore_index=True)


def load_task(task, family='m1000'):
    require_slurm()
    parts, registries, schemas = [], [], []
    for item in inventory(task):
        base = cohort_input_directory(task, item['dataset_id'], family)
        parts.append(np.load(verify_input(base / 'expression.npy'), mmap_mode='r'))
        registries.append(pd.read_csv(verify_input(base / 'samples.csv'), dtype={'sample_id': str}))
        schemas.append(read_json(verify_input(base / 'genes.json')))
    union = schemas[0] if family == 'm1000' else sorted(set().union(*map(set, schemas)))
    frames = []
    for values, registry, genes in zip(parts, registries, schemas):
        if len(values) != len(registry) or values.shape[1] != len(genes):
            raise ValueError('Prepared matrix/schema/registry shape differs')
        if family == 'm1000' and genes != union:
            raise ValueError('M1000 cohorts have inconsistent token gene order')
        frames.append(pd.DataFrame(values, columns=genes).reindex(columns=union).to_numpy(np.float32))
    registry = pd.concat(registries, ignore_index=True)
    if registry.sample_id.duplicated().any():
        raise ValueError('Duplicate sample across prepared cohorts')
    return np.concatenate(frames), registry, union


def load_tcga(cancer, family='m1000'):
    require_slurm()
    base = tcga_input_directory(cancer)
    key = {'m1000': 'm1000', 'penalized_cox': 'linear'}.get(family, 'native')
    array = np.load(verify_input(base / f'{key}.npy'), mmap_mode='r')
    registry = pd.read_csv(verify_input(base / 'samples.csv'), dtype={'sample_id': str})
    genes = read_json(verify_input(base / f'{key}_genes.json'))
    clinical = pd.read_csv(verify_input(base / 'labels.csv'), dtype={'sample_id': str, 'patient_id': str})
    assignments = pd.read_csv(verify_input(base / 'fold_assignments.csv'), dtype={'patient_id': str})
    return array, registry, genes, clinical, assignments
