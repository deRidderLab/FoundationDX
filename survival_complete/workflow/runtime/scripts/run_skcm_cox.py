"""Fit and authenticate the two historical Cox protocols for expanded SKCM."""

import subprocess

import numpy as np
import pandas as pd

from common import core, skcm_r
from common.datasets import load_tcga
from common.splits import assert_partition
from run_glmnet_job import write_partition


def run(job):
    core.authenticate_job_inputs(job)
    runtime = core.read_json(core.ROOT / 'provenance/skcm_glmnet_runtime.json')
    for item in runtime['package']:
        core.check_record(item)
    identity = core.job_identity(job)
    output = core.output_directory(job)
    if core.is_complete(output, identity):
        return
    values, registry, genes, clinical, assignments = load_tcga('SKCM', 'penalized_cox')
    if registry.sample_id.tolist() != clinical.sample_id.tolist() or values.shape != (len(clinical), len(genes)):
        raise RuntimeError('Linear expression and SKCM label order differ')
    index = pd.Index(registry.sample_id)
    truth = clinical.set_index('sample_id', drop=False)
    folds = {}
    for fold in range(1, 6):
        rows = assignments[assignments.fold.eq(fold)]
        train = rows.loc[rows.split.eq('train'), 'patient_id'].tolist()
        test = rows.loc[rows.split.eq('test'), 'patient_id'].tolist()
        assert_partition(clinical, train, test)
        folds[fold] = train, test
    temp = output / 'work'
    events_path = temp / 'outer_training_events.json'
    core.atomic_json(events_path, [truth.loc[train, 'event'].tolist() for train, _ in folds.values()])
    _, env = skcm_r.library_env()
    markers = []
    for fold, (train, test) in folds.items():
        scope = output / 'fits' / f'fold_{fold}'
        planned = {
            head: core.digest({'job_identity': identity, 'head': head, 'fold': fold})
            for head in job['heads']
        }
        missing = [head for head in planned if not core.is_complete(scope / head, planned[head])]
        if missing:
            partition = write_partition(
                temp / f'fold_{fold}', values[index.get_indexer(train)], values[index.get_indexer(test)],
                truth.loc[train].reset_index(drop=True), test, genes, stratified=False,
            )
        for head in missing:
            destination = scope / head
            destination.mkdir(parents=True, exist_ok=True)
            script = core.ROOT / 'scripts/fit_skcm_cox.R'
            subprocess.run(
                [core.config()['rscript'], '--vanilla', str(script), str(partition),
                 str(destination), head, str(fold), str(events_path)], env=env, check=True,
            )
            pred = pd.read_csv(destination / 'predictions.csv', dtype={'sample_id': str})
            selected = core.read_json(destination / 'selection.json')
            if (pred.sample_id.tolist() != test or not pred.fold.eq(fold).all()
                    or not np.isfinite(pred.risk).all() or selected['replay'] is not True):
                raise RuntimeError(f'Invalid raw Cox replay for outer fold {fold}/{head}')
            meta = destination / 'fit_meta.json'
            core.atomic_json(meta, {'job': job, 'head': head, 'fold': fold, 'train_ids': train,
                'test_ids': test, 'n_training': len(train), 'training_events': int(truth.loc[train, 'event'].sum()),
                'head_sha256': core.sha256(destination / 'head.rds'), 'prediction_replay': True,
                'test_outcomes_used_for_fitting': False, 'selected': selected})
            core.complete(destination, planned[head], [destination / name for name in
                ('predictions.csv', 'head.rds', 'fit_meta.json', 'selection.json', 'lambda_path.csv', 'sessionInfo.txt')])
            print(f'Finished SKCM outer fold {fold} {head} lambda={selected["lambda"]}', flush=True)
        markers.extend(scope / head / 'complete.json' for head in planned)
    core.complete(output, identity, markers, job=job, head_fits=len(markers))
