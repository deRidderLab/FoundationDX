#!/usr/bin/env python3
"""Execute one identity-checked analysis unit in the isolated suite."""
from pathlib import Path
import argparse
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.core import ROOT, read_json, job_identity, require_cuda, complete, is_complete, output_directory, verify_input, authenticate_job_inputs, verify_cpu_gate
from common.adapter import Encoder
from common.baselines import BaselineEncoder
from common.datasets import load_task, load_tcga, labels
from common.inputs import FeatureProvider
from common.shared_combat import feature_provider
from common.splits import assert_partition
from common.resources import profile_for_job, smoke_passed
from common.training import fit_unit, score_saved_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, required=True)
    args = parser.parse_args()
    verify_cpu_gate()
    jobs = read_json(ROOT / 'config/jobs.json')
    if args.index < 0 or args.index >= len(jobs):
        raise ValueError('Invalid job index')
    job = jobs[args.index]
    if job['family'] == 'penalized_cox':
        raise RuntimeError('Raw-expression Cox belongs to the CPU glmnet runner')
    profile = profile_for_job(job)
    if os.environ.get('M1000_GPU_PROFILE') != profile:
        raise RuntimeError(f'Job requires its configured GPU profile: {profile}')
    if not smoke_passed(profile):
        raise RuntimeError(f'Missing current-code GPU smoke gate for {profile}')
    device = require_cuda()
    import torch
    torch.set_num_threads(1)
    authenticate_job_inputs(job)
    identity = job_identity(job)
    out = output_directory(job)
    if is_complete(out, identity):
        print(f'Reused authenticated complete unit: {job["job_id"]}', flush=True)
        return
    if job['branch'] == 'tcga':
        values, registry, genes, clinical, assignments = load_tcga(job['cancer'], job['family'])
    else:
        values, registry, genes = load_task(job['task'], job['family'])
        clinical = labels(job['task'])
    if set(registry.sample_id) != set(clinical.sample_id):
        raise ValueError('Expression universe differs from locked modeling population')
    encoder = Encoder(job['state'], device) if job['family'] == 'm1000' else BaselineEncoder(job['family'], genes)
    provider = feature_provider(values, registry, job, encoder, out / 'features', genes)
    extras = []
    if job['branch'] == 'lodo':
        train = clinical[clinical.sample_id.isin(job['train_ids'])].set_index('sample_id', drop=False).loc[job['train_ids']].reset_index(drop=True)
        assert_partition(clinical, job['train_ids'], job['test_ids'], protect_groups=True)
        fit_unit(job, train, job['test_ids'], provider, out / 'fits', identity, device)
    elif job['branch'] == 'tcga':
        indexed = clinical.set_index('sample_id', drop=False)
        all_test = []
        for fold in range(1, 6):
            part = assignments[assignments.fold.eq(fold)]
            tr = part.loc[part.split.eq('train'), 'patient_id'].astype(str).tolist()
            te = part.loc[part.split.eq('test'), 'patient_id'].astype(str).tolist()
            assert_partition(clinical, tr, te)
            all_test.extend(te)
            fit_unit(job, indexed.loc[tr].reset_index(drop=True), te, provider, out / 'fits' / f'fold_{fold}', identity, device, fold)
        if sorted(all_test) != sorted(clinical.sample_id):
            raise ValueError('Incomplete or duplicate outer held-out TCGA coverage')
    else:
        train = clinical[clinical.dataset_id.eq(job['training_dataset'])].reset_index(drop=True)
        test_ids = clinical.loc[clinical.dataset_id.isin(job['external_datasets']), 'sample_id'].tolist()
        assert_partition(clinical, train.sample_id, test_ids)
        if registry.set_index('sample_id').loc[train.sample_id, 'microarray'].any():
            raise ValueError('External training cohort must use native TCGA RNA-seq')
        fit_unit(job, train, test_ids, provider, out / 'fits', identity, device)
        if job['family'] == 'm1000' and 'pseudo_tpm_microarrays_only' in job.get('scoring_routes', []):
            # Same frozen TCGA heads score the microarray bridge; RNA-seq has no
            # redundant pseudo-TPM scoring arm.
            micro = registry.set_index('sample_id').microarray
            score_ids = [s for s in test_ids if bool(micro.loc[s])]
            if score_ids:
                scoring_job = {**job, 'route': 'pseudo_tpm'}
                scorer = FeatureProvider(values, registry, scoring_job, encoder, out / 'features_pseudo_tpm', genes)
                prepared_features = scorer.evaluate_only(score_ids, 'frozen_external_scoring')
                for head in job['heads']:
                    destination = out / 'scores/pseudo_tpm' / head
                    score_saved_head(scoring_job, head, out / 'fits' / head, scorer,
                        train.sample_id.tolist(), score_ids, destination, device, prepared_features)
                    complete(destination, job_identity(scoring_job), [destination / 'predictions.csv', destination / 'score_meta.json'])
                    extras.append(destination / 'complete.json')
                del prepared_features
                scorer.finish()
    provider.finish()
    markers = sorted((out / 'fits').rglob('complete.json'))
    expected = len(job['heads']) * (5 if job['branch'] == 'tcga' else 1)
    if len(markers) != expected:
        raise RuntimeError(f'Incomplete unit: {len(markers)}/{expected} final heads')
    complete(out, identity, markers + extras, job=job, head_fits=expected)


if __name__ == '__main__':
    main()
