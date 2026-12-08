#!/usr/bin/env python3
"""Independent small/large GPU gates using real inputs and full training risk sets."""
from pathlib import Path
import argparse
import gc
import subprocess
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.core import ROOT, BUNDLE, config, read_json, require_cuda, atomic_json, record, code_identity, verify_cpu_gate, authenticate_job_inputs
from common.adapter import Encoder
from common.baselines import BaselineEncoder
from common.datasets import load_task, labels, load_tcga
from common.skcm_design import DESIGN as SKCM_DESIGN
from common.resources import gpu_profiles, smoke_marker
from common.shared_combat import corrected_values, feature_provider
from vendor.survival import BilinearCox, LinearCox, fit_full_batch_cox, predict_risk


def _smoke_job(family):
    jobs = read_json(ROOT / 'config/jobs.json')
    if config().get('design') == SKCM_DESIGN:
        return next(job for job in jobs if job['family'] == family
                    and (family != 'm1000' or job['state'] == 'step558000'))
    transfer = config().get('design') == 'tcga-external'
    return next(job for job in jobs if job['task'] == 'breast' and job['family'] == family
                and (family != 'm1000' or job['state'] == 'step558000')
                and (not transfer or job['correction'] == 'combat_transductive'))


def m1000_smoke(device, directory, job):
    import torch
    subprocess.run([config()['python'], '-B', str(BUNDLE / 'smoke_test.py'), '--device', device], check=True)
    torch.cuda.reset_peak_memory_stats()
    for state in config()['states']:
        encoder = Encoder(state, device)
        with torch.inference_mode():
            tokens = encoder.model.backbone.encode_tokens(torch.zeros((2, 19205), device=device))
        if tuple(tokens.shape) != (2, 19205, 128) or not torch.isfinite(tokens).all():
            raise RuntimeError('Invalid matched-state smoke tokens')
        del encoder, tokens
        torch.cuda.empty_cache()
    inference_peak = {'allocated': torch.cuda.max_memory_allocated(), 'reserved': torch.cuda.max_memory_reserved()}
    skcm = config().get('design') == SKCM_DESIGN
    if skcm:
        values, registry, genes, clinical, assignments = load_tcga('SKCM')
        training = assignments[assignments.split.eq('train')]
        fold = training.groupby('fold').size().idxmax()
        ids = training.loc[training.fold.eq(fold), 'patient_id'].tolist()
        test_ids = assignments.loc[assignments.fold.eq(fold) & assignments.split.eq('test'), 'patient_id'].tolist()[:2]
        train = clinical.set_index('sample_id', drop=False).loc[ids].reset_index(drop=True)
    else:
        values, registry, genes = load_task('breast')
        clinical = labels('breast')
        train = clinical[clinical.dataset_id.eq('TCGA_BRCA')].reset_index(drop=True)
        ids = train.sample_id.tolist()
        test_ids = clinical.loc[~clinical.dataset_id.eq('TCGA_BRCA'), 'sample_id'].tolist()[:2]
    keep = registry.sample_id.isin(ids + test_ids).to_numpy()
    encoder = Encoder('step558000', device)
    provider = feature_provider(values[keep], registry.loc[keep].reset_index(drop=True),
                                job, encoder, directory / 'm1000', genes)
    label = 'largest_skcm_training_fold' if skcm else 'largest_external_training'
    a, b, audit, temporary = provider.pair(ids, test_ids, label)
    histories = {}
    torch.cuda.reset_peak_memory_stats()
    for head in ('bilinear', 'mean', 'max'):
        source = a['tokens' if head == 'bilinear' else head]
        target = b['tokens' if head == 'bilinear' else head]
        model = BilinearCox.build(19205, 128, max(config()['bilinear']['ranks'])) if head == 'bilinear' else LinearCox.build(128)
        model, history = fit_full_batch_cox(source, train.event.to_numpy(), train.time.to_numpy(),
            model=model, lr=.0003, epochs=2, l2=0, device=device, seed=42)
        risk = predict_risk(model, target, device=device)
        if not np.isfinite(risk).all():
            raise RuntimeError('Nonfinite real full-risk-set smoke predictions')
        histories[head] = history
        del model
        torch.cuda.empty_cache()
    peak = {'allocated': torch.cuda.max_memory_allocated(), 'reserved': torch.cuda.max_memory_reserved(),
            'total': torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory}
    del a, b, values, encoder, source, target
    gc.collect()
    provider.cleanup(temporary)
    provider.finish()
    del provider
    torch.cuda.empty_cache()
    return {'official_best_reference_parity': True, 'epoch0_finite': True, 'real_training_n': len(train),
            'bilinear_rank': max(config()['bilinear']['ranks']), 'full_riskset_steps': histories,
            'inference_memory': inference_peak, 'full_batch_memory': peak, 'input_audit': audit}


def baseline_smoke(family, directory, job):
    if config().get('design') == SKCM_DESIGN:
        values, registry, source_genes, _, _ = load_tcga('SKCM', family)
        dataset = 'TCGA_SKCM'
    else:
        values, registry, source_genes = load_task('breast', family)
        dataset = 'TCGA_BRCA'
    # Exercise the production inference chunk: four complete RNA-seq samples for
    # BulkFormer, two sequential one-sample forwards for dense-attention BERT.
    n = 4 if family == 'bulkformer' else 2
    selected = np.flatnonzero(registry.dataset_id.eq(dataset).to_numpy())[:n]
    if len(selected) != n:
        raise RuntimeError(f'Insufficient complete {dataset} samples for the GPU gate')
    extractor = BaselineEncoder(family, source_genes)
    target = directory / family
    samples = registry.iloc[selected]
    context = {'scope': 'profile_smoke_real_TCGA_RNAseq', 'samples': n}
    if config().get('design') == 'tcga-external':
        source, receipt = corrected_values(job, samples, source_genes)
        context.update(correction=job['correction'], shared_combat_receipt=receipt)
    else:
        source = values[selected]
    features = extractor.extract(source, samples.sample_id.tolist(), target, context)
    if features['features'].shape != (n, 256 if family == 'bulkrnabert' else 643):
        raise RuntimeError('Baseline smoke shape differs')
    return {**read_json(target / 'model_audit.json'), 'input_audit': context}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['small', 'large'], required=True)
    args = p.parse_args()
    verify_cpu_gate()
    families = ('m1000', 'bulkformer') if args.profile == 'small' else ('bulkrnabert',)
    jobs = {family: _smoke_job(family) for family in families}
    for job in jobs.values():
        authenticate_job_inputs(job)
    device = require_cuda()
    import torch
    torch.set_num_threads(1)
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    if args.profile == 'small' and total > 24 * 1024**3:
        raise RuntimeError('The small-profile smoke must run on the requested 20GB GPU, not a larger allocation')
    directory = ROOT / 'cache/gpu_smoke' / args.profile
    result = {'m1000': m1000_smoke(device, directory, jobs['m1000'])} if args.profile == 'small' else {}
    result['baseline_audits'] = {family: baseline_smoke(family, directory, jobs[family])
                                 for family in families if family != 'm1000'}
    atomic_json(smoke_marker(args.profile), {'status': 'complete', 'code_identity': code_identity(),
        'profile': args.profile, 'requested_gres': gpu_profiles()[args.profile]['gres'], 'gpu_total_bytes': total,
        **result,
        'encoders': record(ROOT / 'provenance/encoders.json')})
    print(f'Passed {args.profile} GPU gate on {total / 1024**3:.2f} GiB visible memory', flush=True)


if __name__ == '__main__':
    main()
