"""The isolated TCGA primary and metastatic SKCM PFS design."""

from pathlib import Path


DESIGN = 'tcga-skcm-expanded'
COUNTS = {'small': 3, 'large': 1, 'raw': 1}
FROZEN = Path('Datasets/melanoma/tcga_skcm')
OLD_LABELS = Path('survival_complete/tcga/prepared/SKCM/labels.csv')
SCOPED_INPUT = Path('tcga/prepared/SKCM')
# Historical OS exclusions are used only to describe overlap with the PFS cohort.
OS_EXCLUSION_DIGESTS = {
    '4dd58b20109b9fd6ff81b6a75b5e91a7ccecb86859bcb68427663eac5372f513',
    'f3ad893c344d08c63561d289cf11cd54f4b98abd0b0b0909ca25307fae3322bc',
    'e40f47081643f6b1892f3b1134f32b92f9889f2fb544ac0f56a93366e342e9e6',
    '3a413f6780263c7683e868ea6cda341bc0f72d523cf71ba43b1db25fea94918b',
    '48beaa11316d702a22065dc24d6a78caaf2997cf3685245caed3f43a155e536a',
}
COX_MODEL_TO_COMPARISON = {
    'skcm_glmnet_cox_alpha001': 'glmnet_cox_alpha001',
    'historical_glmnet_cox_alpha001': 'glmnet_cox_alpha001',
    'skcm_glmnet_cox_bic_alpha05': 'glmnet_cox_bic_alpha05',
    'historical_glmnet_cox_bic_alpha05': 'glmnet_cox_bic_alpha05',
}
SKCM_VIEW = Path('tcga/outputs/by_cancer/SKCM')
REPLACED_FILES = (
    *(SKCM_VIEW / name for name in ('fit_index.csv', 'metrics.csv', 'predictions.csv.gz')),
    Path('tcga/results/metrics.csv'),
    Path('tcga/results/predictions.csv.gz'),
    *(Path(f'tcga/plots/{metric}_direct_none.{extension}')
      for metric in ('cindex', 'estimate') for extension in ('csv', 'pdf', 'png', 'svg')),
)
NEW_FILES = (
    Path('tcga/README.md'),
    SKCM_VIEW / 'cohort_audit.json',
    Path('tcga/results/tcga_cindex_by_fold.csv'),
    Path('tcga/results/tcga_fold_standardization.csv'),
    Path('tcga/results/equal_cohort_means.csv'),
)


def jobs_for(jobs):
    primary_run = [job for job in jobs if job.get('cancer') == 'SKCM' and job['branch'] == 'tcga'
                   and job['family'] != 'penalized_cox']
    expected = {
        ('m1000', 'epoch0', ('bilinear', 'mean', 'max'), 'direct'),
        ('m1000', 'step558000', ('bilinear', 'mean', 'max'), 'direct'),
        ('bulkrnabert', 'pretrained', ('cox',), 'native_source_coordinate'),
        ('bulkformer', 'pretrained', ('cox',), 'native_source_coordinate'),
    }
    if (len(primary_run) != len(expected)
            or {(j['family'], j['state'], tuple(j['heads']), j['route']) for j in primary_run} != expected
            or any(j['task'] != 'tcga' or j['correction'] != 'none' for j in primary_run)):
        raise RuntimeError('The four original in-domain SKCM units changed')
    return [*primary_run, {
        'job_id': 'raw_cox_skcm', 'task': 'tcga', 'cancer': 'SKCM', 'branch': 'tcga',
        'family': 'penalized_cox', 'state': 'refit', 'heads': ['cox', 'cox_bic'],
        'route': 'raw_expression', 'correction': 'none',
    }]


def settings_for(settings):
    return {**settings, 'design': DESIGN, 'tasks': ['tcga'], 'cancers': ['SKCM'], 'raw_pilot_indices': []}


def browse_alias(family, state):
    if family == 'm1000':
        return {'epoch0': 'm1000_epoch0', 'step558000': 'm1000_best_step558000'}[state]
    return {'bulkformer': 'bulkformer', 'bulkrnabert': 'bulkrnabert',
            'penalized_cox': 'glmnet_cv_and_bic'}[family]


def input_records_for(inventory, contract):
    files = [item for item in inventory['files']
             if item['path'].startswith(('Pretraining/', str(FROZEN) + '/'))
             or item['path'] == str(OLD_LABELS)]
    required = {str(OLD_LABELS)} | {
        str(FROZEN / panel / name)
        for panel in ('m1000', 'native')
        for name in ('samples.csv', 'genes.json', 'expression.npy')
    }
    if not required <= {item['path'] for item in files}:
        raise RuntimeError('Missing frozen SKCM reference inputs')
    files.append({**contract['pfs'], 'external_tcga': False})
    return {**inventory, 'files': files}


def source_paths(package, contract):
    """Resolve registered expression and annotation inputs relative to the installed package."""
    return {role: package / item['path'] for role, item in contract['sources'].items()}


def check_source_sizes(package, contract):
    inputs = [(package / contract['pfs']['path'], contract['pfs'])]
    inputs.extend((path, contract['sources'][role]) for role, path in source_paths(package, contract).items())
    for path, item in inputs:
        if not path.is_file() or path.stat().st_size != item['bytes']:
            raise RuntimeError(f'Missing or changed registered SKCM input: {path}')
        with path.open('rb') as stream:
            stream.read(1)
