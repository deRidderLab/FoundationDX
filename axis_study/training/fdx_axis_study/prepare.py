"""Freeze the first expression row per TCGA patient and training-only references."""
import collections
import csv
import hashlib
from pathlib import Path
import numpy as np
from .common import ROOT, REPO, DATA, config, read_json, sha256, checked, digest, locked, atomic_json


def patient_id(value):
    parts = str(value).strip().upper().replace('.', '-').split('-')
    if len(parts) < 3 or parts[0] != 'TCGA':
        raise ValueError('Unexpected patient barcode')
    return '-'.join(parts[:3])


def scan_metadata(source, expected_sha256):
    """Source row order is the tie breaker, independent of barcode spelling."""
    counts = collections.Counter(); metadata = {}; h = hashlib.sha256()
    with Path(source).open('rb') as f:
        header_raw = next(f); h.update(header_raw)
        header = next(csv.reader([header_raw.decode()]))
        pid_col, cancer_col = header.index('Unnamed: 0'), header.index('cancer')
        if pid_col > 2 or cancer_col > 2 or len(header) != len(set(header)):
            raise ValueError('TCGA metadata layout changed')
        for row, line in enumerate(f):
            h.update(line)
            fields = next(csv.reader([b','.join(line.split(b',', 3)[:3]).decode()]))
            pid = patient_id(fields[pid_col]); cancer = fields[cancer_col]
            counts[pid] += 1
            metadata.setdefault(pid, {'patient': pid, 'cancer': cancer, 'source_row': row, 'cms': ''})
    if h.hexdigest() != expected_sha256:
        raise ValueError('TCGA expression source changed')
    return header, metadata, counts


def cms_labels():
    """Use the supplied workbook, including labels previously excluded for duplicates."""
    from fdx_tcga_probes.workbook import read_sheet
    quality = read_json(REPO / 'fdx_tcga_probes/prepared/data_quality.json')
    old_config = read_json(REPO / 'fdx_tcga_probes/config.json')
    target = checked(REPO / 'fdx_tcga_probes/TCGA.annot.xlsx', quality['annotation_sha256'])
    labels = {}
    for row in read_sheet(target, old_config['annotation_sheet']):
        pid = patient_id(row['patient'])
        if pid in labels or patient_id(row['sample']) != pid or row['sample_type'] != 'Primary Tumor':
            raise ValueError('Unexpected CMS annotation identity')
        label = row[old_config['target_column']]
        if label not in old_config['classes'] + old_config['exclude_labels']:
            raise ValueError('Unexpected CMS annotation label')
        labels[pid] = label
    return labels


def choose_cohorts(metadata, labels, per_cancer, seed):
    """Balanced selection uses expression eligibility alone, never CMS availability."""
    rng = np.random.default_rng(seed); balanced = []
    for cancer in sorted({row['cancer'] for row in metadata.values()}):
        eligible = sorted(pid for pid, row in metadata.items() if row['cancer'] == cancer)
        if len(eligible) < per_cancer:
            raise ValueError(f'{cancer} has fewer than {per_cancer} eligible unique patients')
        balanced.extend(sorted(rng.choice(eligible, per_cancer, replace=False).tolist()))
    coad = sorted(pid for pid, row in metadata.items() if row['cancer'] == 'COAD'
                  and labels.get(pid) in ['CMS1', 'CMS2', 'CMS3', 'CMS4'])
    return balanced, coad


def coad_identity(values, patients, indices):
    """A representation-independent assertion that Probe 2's cohort stays unchanged."""
    return {'patients': digest([(patients[int(i)]['patient'], patients[int(i)]['cms']) for i in indices]),
            'model_input': hashlib.sha256(np.ascontiguousarray(values[indices]).tobytes()).hexdigest(),
            'count': len(indices)}


def preparation_signature():
    import inspect
    cfg=config()['probe']
    keys=['cohort_seed','reference_profiles','pathway_collections','pathway_min_genes','pathway_max_genes',
          'kegg_source','duplicate_expression_patients','patients_per_cancer','primary_cohort','supplementary_cohort']
    functions=[patient_id,scan_metadata,cms_labels,choose_cohorts,coad_identity,prepare]
    return digest({'schema':'frozen_cohort_inputs_v4', 'inputs':{key:cfg[key] for key in keys},
                   'preparation_functions':{f.__name__:inspect.getsource(f) for f in functions},
                   'quality': sha256(REPO / 'fdx_tcga_probes/prepared/data_quality.json'),
                   'annotation': sha256(REPO / 'fdx_tcga_probes/TCGA.annot.xlsx'),
                   'annotation_code': sha256(REPO / 'fdx_tcga_probes/workbook.py'),
                   'genes': sha256(DATA / 'gene_names.txt'), 'normalization': sha256(DATA / 'preprocessing.json'),
                   'split': sha256(DATA / 'train_val_split.json'),
                   'programs': sha256(REPO / 'fdx_attention_study/biology/prepared/programs.npz'),
                   'kegg': sha256(REPO / config()['probe']['kegg_source']),
                   'pathway_code': sha256(ROOT / 'pathways.py')})


def prepare():
    folder = ROOT / 'prepared'; folder.mkdir(exist_ok=True)
    with locked(folder / 'prepare.lock'):
        sig = preparation_signature()
        target = folder / 'receipt.json'
        if target.exists():
            receipt = read_json(target)
            if receipt['signature'] != sig:
                raise ValueError('Prepared panel fingerprint changed')
            for name, checksum in receipt['files'].items():
                checked(folder / name, checksum)
            return receipt
        cfg = config()['probe']
        quality = read_json(REPO / 'fdx_tcga_probes/prepared/data_quality.json')
        genes = (DATA / 'gene_names.txt').read_text().splitlines()
        if len(genes) != 19205 or len(set(genes)) != len(genes):
            raise ValueError('Unexpected canonical gene order')
        if cfg['duplicate_expression_patients'] != 'first_source_row':
            raise ValueError('Unregistered patient profile selection rule')
        source = Path(quality['expression_path'])
        header, metadata, counts = scan_metadata(source, quality['expression_sha256'])
        pid_col = header.index('Unnamed: 0')
        labels = cms_labels()
        with (REPO / 'fdx_tcga_probes/prepared/patients.csv').open() as f:
            cms_patients = [r for r in csv.DictReader(f) if r['cancer'] == 'COAD']
        old_rows = {r['patient']: int(r['row']) for r in cms_patients}
        balanced_ids, coad_ids = choose_cohorts(metadata, labels, cfg['patients_per_cancer'], cfg['cohort_seed'])
        chosen = []
        for pid in sorted(set(balanced_ids) | set(coad_ids)):
            row = dict(metadata[pid], cms=labels.get(pid, '') if metadata[pid]['cancer'] == 'COAD' else '',
                       expression_rows=counts[pid])
            if pid in old_rows:
                row['old_row'] = old_rows[pid]
            chosen.append(row)
        if len({r['patient'] for r in chosen}) != len(chosen):
            raise ValueError('Patient panel is not unique')
        for row in chosen:
            row['expression_rows'] = counts[row['patient']]
        mapping = {g: i for i, g in enumerate(header)}
        indices = [mapping[g] for g in genes]
        stats = read_json(DATA / 'preprocessing.json')['standardization']
        mean, std = np.asarray(stats['mean'], np.float64), np.asarray(stats['std'], np.float64)
        if (std <= 0).any() or not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError('Invalid frozen normalization')
        values = np.empty((len(chosen), len(genes)), dtype=np.float32)
        by_pid = {r['patient']: i for i, r in enumerate(chosen)}
        found = set()
        with source.open('rb') as f:
            next(f)
            for row, line in enumerate(f):
                fields = next(csv.reader([b','.join(line.split(b',', 3)[:3]).decode()]))
                pid = patient_id(fields[pid_col])
                if pid not in by_pid:
                    continue
                i = by_pid[pid]
                if row != chosen[i]['source_row']:
                    continue
                if i in found:
                    raise ValueError('Selected source row was repeated')
                raw = next(csv.reader([line.decode()]))
                if len(raw) != len(header):
                    raise ValueError('Expression row width changed')
                x = np.asarray([float(raw[j]) for j in indices], np.float32)
                if not np.isfinite(x).all() or (x < 0).any():
                    raise ValueError('Invalid raw patient expression')
                values[i] = ((np.log1p(x).astype(np.float64) - mean) / std).astype(np.float32)
                found.add(i)
        if len(found) != len(chosen):
            raise ValueError('Missing selected patients')
        old_values = np.load(REPO / 'fdx_tcga_probes/prepared/model_input.npy', mmap_mode='r')
        for i, r in enumerate(chosen):
            if 'old_row' in r and not np.array_equal(values[i], old_values[r['old_row']]):
                raise ValueError('COAD normalization differs from the registered prepared cohort')
        split = read_json(DATA / 'train_val_split.json')
        order = np.argsort(np.asarray(split['train_sample_ids'], dtype=str), kind='stable')
        selected = np.random.default_rng(cfg['cohort_seed']).choice(order, cfg['reference_profiles'], replace=False)
        selected = np.array(sorted(selected.tolist(), key=lambda i: split['train_sample_ids'][i]), dtype=np.int64)
        if not set(split['train_sample_ids']).isdisjoint(split['val_sample_ids']):
            raise ValueError('ARCHS4 training/validation identifiers overlap')
        reference = [{'train_row': int(i), 'patient': split['train_sample_ids'][int(i)]} for i in selected]
        np.save(folder / 'model_input.npy', values, allow_pickle=False)
        np.save(folder / 'reference_indices.npy', selected, allow_pickle=False)
        atomic_json(folder / 'patients.json', chosen); atomic_json(folder / 'reference.json', reference)
        (folder / 'gene_names.txt').write_text('\n'.join(genes) + '\n')
        by_pid = {r['patient']: i for i, r in enumerate(chosen)}
        coad = [by_pid[pid] for pid in coad_ids]
        pan = [by_pid[pid] for pid in balanced_ids]
        identity = coad_identity(values, chosen, np.asarray(coad, np.int64))
        prior_identity = folder / 'coad_frozen_identity.json'
        if prior_identity.exists() and read_json(prior_identity) != identity:
            raise ValueError('Probe 2 full COAD cohort changed during Probe 1 revision')
        atomic_json(prior_identity, identity)
        np.save(folder / 'coad_indices.npy', np.asarray(coad, np.int64), allow_pickle=False)
        np.save(folder / 'pan_cancer_indices.npy', np.asarray(pan, np.int64), allow_pickle=False)
        atomic_json(folder / 'pan_cancer_patients.json', [dict(chosen[i], union_row=i) for i in pan])
        atomic_json(folder / 'coad_patients.json', [dict(chosen[i], union_row=i) for i in coad])
        from .pathways import prepare_pathways
        pathway_meta=prepare_pathways()
        receipt = {'schema': 'fdx_axis_patient_panel_v4', 'signature': sig,
                   'patients': len(chosen), 'cancers': len(set(r['cancer'] for r in chosen)), 'coad': len(coad),
                   'balanced_pan_cancer_patients': len(pan), 'patients_per_cancer': cfg['patients_per_cancer'],
                   'balanced_cancer_counts': dict(collections.Counter(chosen[i]['cancer'] for i in pan)),
                   'balanced_coad_labeled': sum(chosen[i]['cms'] in ['CMS1','CMS2','CMS3','CMS4']
                                                for i in pan if chosen[i]['cancer']=='COAD'),
                   'coad_identity': identity,
                   'cms_counts': dict(collections.Counter(chosen[i]['cms'] for i in coad)),
                   'duplicate_expression_patients_rule': cfg['duplicate_expression_patients'],
                   'source_multiple_row_patients': sum(n > 1 for n in counts.values()),
                   'selected_multiple_row_patients': sum(r['expression_rows'] > 1 for r in chosen),
                   'coad_multiple_row_patients': sum(chosen[i]['expression_rows'] > 1 for i in coad),
                   'source_expression_sha256': quality['expression_sha256'], 'genes': len(genes),
                   'pathways': pathway_meta['counts'], 'reference_profiles': len(reference),
                   'files': {name: sha256(folder/name) for name in ['model_input.npy','reference_indices.npy',
                             'patients.json','reference.json','gene_names.txt','coad_indices.npy','pathways.npz','pathways.json',
                             'pan_cancer_indices.npy','pan_cancer_patients.json','coad_patients.json','coad_frozen_identity.json']}}
        atomic_json(target, receipt)
        return receipt


def load_panel():
    receipt = read_json(ROOT / 'prepared/receipt.json')
    return (np.load(ROOT / 'prepared/model_input.npy', mmap_mode='r'),
            read_json(ROOT / 'prepared/patients.json'), receipt)
