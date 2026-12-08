"""Build a PFS cohort using the archived melanoma transfer expression pipeline."""

from collections import Counter
import hashlib
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import core, skcm_design, skcm_r
from common.splits import assert_partition, inner_plan
from vendor.skcm_expression import protein_coding_map, read_linear_tpm


def source_expression(contract):
    sources = skcm_design.source_paths(core.PACKAGE, contract)
    inventory = {}
    for role, path in sources.items():
        expected = contract['sources'][role]
        if path.is_absolute() and path.is_relative_to(core.PACKAGE):
            path = core.local(path)
        if path.stat().st_size != expected['bytes'] or core.sha256(path) != expected['sha256']:
            raise RuntimeError(f'Historical SKCM {role} expression source changed: {path}')
        inventory[role] = {**expected, 'resolved_path': str(path)}
    mapping, mapping_audit = protein_coding_map(sources['annotation'])
    primary = read_linear_tpm(sources['primary'], mapping)
    metastatic = read_linear_tpm(sources['metastatic'], mapping)
    overlap = sorted(set(primary.index) & set(metastatic.index))
    overlap_digest = hashlib.sha256("\n".join(overlap).encode()).hexdigest()
    if len(overlap) != 2 or overlap_digest != "d0c72ae1e324606969c429a2c19ade8353299af7c70981de211bd75969e16874":
        raise RuntimeError(f'Historical SKCM primary/metastatic duplicate patients changed: {overlap}')
    metastatic = metastatic.drop(index=overlap)
    specimens = {**dict.fromkeys(primary.index, 'primary'), **dict.fromkeys(metastatic.index, 'metastatic')}
    linear = pd.concat([primary, metastatic]).sort_index()
    logged = np.log2(linear + 1.0)
    return linear, logged, specimens, inventory, {'mapping': mapping_audit, 'primary_kept': overlap}


def verify_frozen_panel(logged, specimens, panel):
    reference = core.PACKAGE / skcm_design.FROZEN / panel
    genes = core.read_json(core.verify_input(reference / 'genes.json'))
    samples = pd.read_csv(core.verify_input(reference / 'samples.csv'), dtype=str)
    matrix = np.load(core.verify_input(reference / 'expression.npy'), mmap_mode='r', allow_pickle=False)
    if (samples.sample_id.duplicated().any() or matrix.shape != (len(samples), len(genes))
            or len(genes) != len(set(genes))):
        raise RuntimeError('Malformed frozen melanoma_oneModel expression schema')
    positions = logged.index.get_indexer(samples.sample_id)
    if (positions < 0).any() or any(
        f'tcga_skcm_{specimens[case]}' != kind
        for case, kind in zip(samples.sample_id, samples.source_dataset_id, strict=True)
    ):
        raise RuntimeError('Rebuilt raw data do not reproduce the frozen SKCM specimens')
    values = logged.reindex(columns=genes).to_numpy(np.float32) * np.float32(np.log(2.0))
    shared = values[positions]
    np.testing.assert_array_equal(np.isnan(shared), np.isnan(matrix))
    # Account for rounding through the archived log2 CSV and float32 conversion.
    np.testing.assert_allclose(shared, matrix, rtol=0.0, atol=2e-6, equal_nan=True)
    absolute_difference = float(np.nanmax(np.abs(shared - matrix)))
    values[positions] = matrix
    return values, genes, {'shared_profiles': len(positions), 'max_abs_rounding_difference': absolute_difference}


def join_pfs(path, old_path, specimens):
    source = pd.read_csv(path, dtype=str)
    if source.columns.tolist() != ['Unnamed: 0', 'PFS', 'PFS.time']:
        raise RuntimeError('Expected the original patient, PFS and PFS.time columns')
    pfs = source.rename(columns={'Unnamed: 0': 'patient_id', 'PFS': 'event', 'PFS.time': 'time'})
    pfs.patient_id = pfs.patient_id.str.strip().str.upper()
    if not pfs.patient_id.str.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}').fillna(False).all():
        raise RuntimeError('Invalid TCGA participant barcode in the PFS file')
    pfs = pfs.set_index('patient_id', verify_integrity=True)
    for name in ('event', 'time'):
        pfs[name] = pd.to_numeric(pfs[name], errors='coerce')
    valid = pfs.event.isin([0, 1]) & np.isfinite(pfs.time) & pfs.time.ge(0)
    matched = set(specimens) & set(pfs.index[valid])
    old = pd.read_csv(old_path, dtype={'patient_id': str}).set_index('patient_id', verify_integrity=True)
    if (not set(old.index) <= matched
            or not (pfs.loc[old.index, ['event', 'time']] == old[['event', 'time']]).all().all()
            or any(specimens[patient] != 'primary' for patient in old.index)):
        raise RuntimeError('Rebuilt expression and PFS labels must retain the original 103 primary cases and outcomes')
    eligible = sorted(matched - set(old.index))
    pfs = pfs.loc[old.index.tolist() + eligible].reset_index()
    pfs['sample_id'] = pfs.patient_id
    pfs['event'] = pfs.event.astype(int)
    pfs['source_dataset_id'] = 'tcga_skcm_' + pfs.patient_id.map(specimens)
    pfs['dataset_id'] = pfs['lodo_group_id'] = 'TCGA_SKCM'
    pfs['endpoint'], pfs['time_unit'] = 'PFS', 'days'
    return pfs


def prepare():
    root = core.ROOT
    jobs = core.read_json(root / 'config/jobs.json')
    if jobs != skcm_design.jobs_for(jobs) or core.expected_fits() != 50:
        raise RuntimeError('Unexpected expanded SKCM run scope')
    if (root / 'provenance/cpu_gate.json').exists():
        core.verify_cpu_gate()
        prepared = core.read_json(root / 'provenance/prepared.json')
        for item in prepared['derived_inputs']:
            core.check_record(item)
        for job in jobs:
            core.is_complete(core.output_directory(job), core.job_identity(job))
        print('Reused authenticated SKCM preparation', flush=True)
        return
    contract = core.read_json(root / 'config/tcga_skcm.json')
    base = core.tcga_input_directory('SKCM')
    base.mkdir(parents=True, exist_ok=True)
    for name in ('reports', 'tcga/results', 'tcga/plots', 'tcga/outputs'):
        core.local(root / name).mkdir(parents=True, exist_ok=True)
    paths = core.input_inventory()
    pfs_path = core.verify_input(core.PACKAGE / contract['pfs']['path'])
    old = core.verify_input(core.PACKAGE / skcm_design.OLD_LABELS)
    linear, logged, specimens, inventory, audit = source_expression(contract)
    labels = join_pfs(pfs_path, old, specimens)
    ids = labels.sample_id.tolist()
    positions = logged.index.get_indexer(ids)
    panel_audits = {}
    for panel in ('m1000', 'native'):
        values, genes, panel_audits[panel] = verify_frozen_panel(logged, specimens, panel)
        np.save(base / f'{panel}.npy', values[positions], allow_pickle=False)
        core.atomic_json(base / f'{panel}_genes.json', genes)
    np.save(base / 'linear.npy', linear.loc[ids].to_numpy(np.float64), allow_pickle=False)
    core.atomic_json(base / 'linear_genes.json', linear.columns.tolist())
    labels.to_csv(base / 'labels.csv', index=False)
    registry = labels[['sample_id', 'patient_id', 'dataset_id', 'source_dataset_id', 'lodo_group_id']].copy()
    registry['microarray'], registry['source_coordinate'] = False, 'prepared_log2_times_ln2'
    registry.to_csv(base / 'samples.csv', index=False)
    parts = []
    for fold, (train, test) in enumerate(
        KFold(n_splits=5, shuffle=True, random_state=contract['outer_seed']).split(labels), 1
    ):
        assert_partition(labels, labels.sample_id.iloc[train], labels.sample_id.iloc[test])
        inner = inner_plan(labels.iloc[train].reset_index(drop=True), jobs[0])
        if len(inner) != 3 or not labels.event.iloc[test].sum():
            raise RuntimeError(f'SKCM fold {fold} lacks the required PFS events')
        for name, subset in [('train', train), ('test', test)]:
            parts.append(pd.DataFrame({'fold': fold, 'split': name, 'patient_id': labels.patient_id.iloc[subset]}))
    pd.concat(parts, ignore_index=True).to_csv(base / 'fold_assignments.csv', index=False)
    by_specimen = labels.groupby('source_dataset_id').event.agg(['size', 'sum'])
    if len(by_specimen) != 2 or by_specimen['sum'].min() < 1:
        raise RuntimeError('Expanded SKCM requires eligible primary and metastatic cases with PFS events')
    counts = {'jobs': len(jobs), 'new_final_heads': 50, 'metric_cells': 10,
              'patients': len(labels), 'events': int(labels.event.sum()),
              'predictions': 10 * len(labels)}
    core.atomic_json(base / 'cohort_audit.json', {
        **audit, 'source_counts': dict(Counter(specimens.values())), 'counts': counts,
        'by_specimen': {key: {'patients': int(row['size']), 'events': int(row['sum'])}
                        for key, row in by_specimen.iterrows()},
        'frozen_expression_agreement': panel_audits,
        'included_old_os_exclusions': sorted(case for case in ids
                                             if hashlib.sha256(case.encode()).hexdigest() in skcm_design.OS_EXCLUSION_DIGESTS),
        'outside_pfs_eligibility': sorted(set(specimens) - set(ids)),
        'policy': 'historical_expression_sources_and_preprocessing_with_PFS_eligibility',
    })
    print(f'SKCM PFS cohort: {counts}; {by_specimen.to_dict(orient="index")}', flush=True)
    print('Verified shared primary and metastatic expression against both frozen panels', flush=True)
    core.atomic_json(root / 'provenance/skcm_glmnet_runtime.json', skcm_r.install(contract['glmnet']))
    core.atomic_json(root / 'provenance/staging.json', {'status': 'passed', 'design': skcm_design.DESIGN,
        'code_identity': core.code_identity(), 'raw_files': inventory, 'files': list(paths.values())})
    derived = [core.record(path) for path in sorted(base.iterdir())]
    core.atomic_json(root / 'provenance/prepared.json', {'status': 'passed', 'code_identity': core.code_identity(),
        'derived_inputs': derived, 'counts': counts, 'fresh_run': True})
    shutil.copyfile(root / 'config/encoders.json', root / 'provenance/encoders.json')
    core.atomic_json(root / 'reports/expected_counts.json', counts)
    proofs = ('provenance/prepared.json', 'provenance/staging.json', 'provenance/encoders.json',
              'provenance/skcm_glmnet_runtime.json', 'config/input_records.json')
    core.atomic_json(root / 'provenance/cpu_gate.json', {'status': 'passed',
        'code_identity': core.code_identity(), 'files': [core.record(root / name) for name in proofs],
        'counts': counts, 'gpu_used': False})
    core.verify_cpu_gate()
