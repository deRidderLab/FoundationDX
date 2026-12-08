"""The locked TCGA-trained schedule, shared by the launcher and its snapshot."""

DESIGN = 'tcga-external'
TASKS = ('melanoma', 'soft_tissue_sarcoma', 'breast', 'colon')
PANELS = ('m1000', 'native')
MODELS = (
    ('m1000', 'epoch0', ('bilinear', 'mean', 'max')),
    ('m1000', 'step558000', ('bilinear', 'mean', 'max')),
    ('penalized_cox', 'raw', ('cox', 'cox_bic')),
    ('bulkrnabert', 'pretrained', ('cox',)),
    ('bulkformer', 'pretrained', ('cox',)),
)


def jobs_for(contract):
    studies = contract['tasks']
    if (contract['schema'] != 'm1000_tcga_external_v1' or contract['design'] != DESIGN
            or tuple(study['task'] for study in studies) != TASKS):
        raise ValueError('Invalid TCGA transfer contract')
    jobs = []
    for study in studies:
        task = study['task']
        cohorts = study['external_datasets']
        arms = ['none', 'combat_transductive'] if task in TASKS[:2] else ['combat_transductive']
        if (study['corrections'] != arms or len(set(cohorts)) != len(cohorts)
                or study['training_dataset'] in cohorts):
            raise ValueError(f'Invalid transfer arms or cohorts for {task}')
        for correction in arms:
            for family, state, heads in MODELS:
                route = 'direct' if family == 'm1000' else 'native_source_coordinate'
                jobs.append({
                    'task': task, 'branch': 'external', 'correction': correction,
                    'family': family, 'state': state, 'heads': list(heads), 'route': route,
                    'scoring_routes': [route], 'job_id': f'{len(jobs):04d}_{family}_{correction}',
                    'training_dataset': study['training_dataset'], 'external_datasets': list(cohorts),
                })
    return jobs


def settings_for(settings):
    corrections = ['none', 'combat_transductive']
    return {
        **settings, 'design': DESIGN, 'tasks': list(TASKS), 'cancers': [],
        'raw_pilot_indices': [], 'routes': ['direct'], 'corrections': corrections,
        'external_corrections': corrections,
        'brca_transductive_scope': 'TCGA_BRCA_and_all_registered_external_cohorts_once_per_input_panel',
        'transductive_population': 'locked_TCGA_training_and_all_external_expression',
        'combat_gene_schema': 'ordered_M1000_panel_or_sorted_native_union',
        'combat_missing_policy': 'pooled_median_for_fitting_restore_original_missing_after_correction',
    }


def input_records_for(inventory):
    prefixes = ('Pretraining/', *(f'Datasets/{task}/' for task in TASKS),
                'survival_complete/breast/splits/', 'survival_complete/colon/splits/')
    return {**inventory, 'files': [r for r in inventory['files'] if r['path'].startswith(prefixes)]}


def combat_slots():
    return tuple((task, panel) for task in TASKS for panel in PANELS)
