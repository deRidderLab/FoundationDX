"""Protected outer groups are separate from dataset batches and Cox strata."""
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from vendor.survival import dataset_lodo_fold_plan, stratified_folds
from .core import config


def assert_partition(labels, train_ids, test_ids, *, protect_groups=False):
    if labels.sample_id.duplicated().any():
        raise ValueError('Duplicate cohort sample identity')
    train_ids, test_ids = list(train_ids), list(test_ids)
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids):
        raise ValueError('Duplicate split membership')
    if set(train_ids) & set(test_ids) or set(train_ids) | set(test_ids) != set(labels.sample_id):
        raise ValueError('Split does not partition the complete modeling population')
    indexed = labels.set_index('sample_id')
    train, test = indexed.loc[train_ids], indexed.loc[test_ids]
    if set(train.patient_id) & set(test.patient_id):
        raise ValueError('Patient occurs on both sides of a split')
    if protect_groups and set(train.lodo_group_id) & set(test.lodo_group_id):
        raise ValueError('A protected study family crosses the outer split')


def outer_groups(labels):
    result = []
    for group in sorted(labels.lodo_group_id.unique()):
        held = labels.lodo_group_id.eq(group)
        tr, te = labels.loc[~held, 'sample_id'].tolist(), labels.loc[held, 'sample_id'].tolist()
        assert_partition(labels, tr, te, protect_groups=True)
        result.append({'heldout_group': group, 'heldout_datasets': sorted(labels.loc[held, 'dataset_id'].unique()),
                       'train_ids': tr, 'test_ids': te})
    return result


def inner_plan(labels, job):
    event = labels.event.to_numpy(int)
    if job['branch'] == 'lodo' and job['task'] == 'melanoma':
        plans = dataset_lodo_fold_plan(event, labels.time.to_numpy(float),
                                      labels.lodo_group_id.to_numpy(str), config()['eligibility'])
        result = []
        for p in plans:
            if not p.eligible:
                raise ValueError(f'Ineligible protected inner group: {p.audit}')
            train, valid = labels.iloc[p.train_index], labels.iloc[p.valid_index]
            assert_partition(labels, train.sample_id, valid.sample_id, protect_groups=True)
            if train.groupby('dataset_id').event.sum().lt(1).any():
                raise ValueError('Inner Cox dataset stratum has no event')
            result.append((p.fold_index, p.train_index, p.valid_index))
        return result
    if job['branch'] == 'lodo':
        folds = stratified_folds(event, 3, config()['inner_seed'], strata=labels.dataset_id.to_numpy(str))
    elif job['branch'] == 'tcga':
        folds = KFold(n_splits=3, shuffle=True, random_state=config()['inner_seed']).split(np.arange(len(labels)))
    else:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=config()['inner_seed']).split(np.arange(len(labels)), event)
    result = [(i, np.asarray(t), np.asarray(v)) for i, (t, v) in enumerate(folds, 1)]
    for _, ti, vi in result:
        assert_partition(labels, labels.iloc[ti].sample_id, labels.iloc[vi].sample_id)
        if job['branch'] == 'lodo' and labels.iloc[ti].groupby('dataset_id').event.sum().lt(1).any():
            raise ValueError('Inner dataset stratum has no event')
    return result
