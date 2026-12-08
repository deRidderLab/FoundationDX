#!/usr/bin/env python3
"""GPU-only native model-specific alignment and frozen pooled extraction."""
from pathlib import Path
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.core import ROOT, require_slurm, read_json, local, atomic_json, software_versions


def align_source(values, source_genes, model_genes, fill):
    if len(source_genes) != values.shape[1] or len(set(source_genes)) != len(source_genes):
        raise ValueError('Source gene schema is ambiguous')
    lookup = {g: i for i, g in enumerate(source_genes)}
    result = np.full((len(values), len(model_genes)), fill, np.float32)
    for column, gene in enumerate(model_genes):
        if gene in lookup:
            result[:, column] = values[:, lookup[gene]]
    if np.isfinite(fill):
        result[~np.isfinite(result)] = fill
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=['bulkrnabert', 'bulkformer'], required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--genes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_slurm()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if not visible or visible == '-1':
        raise RuntimeError('No Slurm-visible GPU for baseline extraction')
    print({'CUDA_VISIBLE_DEVICES': visible, 'family': args.family}, flush=True)
    if args.family == 'bulkrnabert':
        import jax
        gpu_devices = jax.devices('gpu')
        print({'jax_visible_gpu_count': len(gpu_devices), 'devices': [str(x) for x in gpu_devices]}, flush=True)
        if not gpu_devices:
            raise RuntimeError('JAX sees no Slurm-visible GPU')
    else:
        from common.core import require_cuda, seed_everything
        require_cuda()
        seed_everything(0)
        import torch
        torch.cuda.reset_peak_memory_stats()
    from vendor.pooled_models import load_pooled_adapter
    model_config = next(x for x in read_json(ROOT / 'config/baseline_models.json') if x['family'] == args.family)
    if 'input_preprocessing' not in model_config:
        policies = list(model_config['input_preprocessing_by_task'].values())
        if not all(p == policies[0] for p in policies):
            raise RuntimeError('Baseline task input policies are inconsistent')
        model_config['input_preprocessing'] = policies[0]
    adapter = load_pooled_adapter(model_config, 'cuda')
    source = np.load(local(args.source), mmap_mode='r')
    source_genes = read_json(local(args.genes))
    source_lookup = {g: i for i, g in enumerate(source_genes)}
    source_observed = np.isfinite(source).any(axis=0)
    observed_positions = sum(g in source_lookup and bool(source_observed[source_lookup[g]]) for g in adapter.gene_order)
    # All data providers store natural-log direct coordinates; historical
    # adapters accept log2 coordinates and apply their own checkpoint bridge.
    aligned = align_source(source, source_genes, adapter.gene_order, adapter.alignment_fill_values()) / np.float32(np.log(2.))
    features = adapter.pooled_features(aligned, chunk_size=1 if args.family == 'bulkrnabert' else 4, dtype='float32')
    if args.family == 'bulkrnabert':
        stats = gpu_devices[0].memory_stats() or {}
        memory = {'runtime': 'jax', **{key: int(stats[key]) for key in
                  ('bytes_in_use', 'peak_bytes_in_use', 'bytes_limit', 'peak_pool_bytes') if key in stats}}
    else:
        memory = {'runtime': 'torch', 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                  'total_bytes': torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory}
    output = local(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'features.npy', features)
    audit = adapter.preprocessing_audit()
    audit.update({'source_genes': len(source_genes), 'observed_model_token_positions': int(observed_positions),
                  'source_gene_schema': source_genes, 'CUDA_VISIBLE_DEVICES': visible,
                  'gpu_profile': os.environ.get('M1000_GPU_PROFILE'), 'gpu_memory': memory,
                  'software_versions': software_versions(),
                  'source_outcomes_used': False})
    atomic_json(output / 'model_audit.json', audit)


if __name__ == '__main__':
    main()
