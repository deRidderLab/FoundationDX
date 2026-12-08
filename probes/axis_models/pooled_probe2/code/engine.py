"""Learned-PMA extraction and readout geometry; no training or cohort changes."""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import silhouette_score

from ..common import (ROOT, DATA, config, read_json, digest, sha256, checked,
                      atomic_json, atomic_npz, locked, storage_guard, verify_protocol)
from ..prepare import load_panel
from ..probes import load_encoder
from ..math import cosine_from_gram, class_pairs
from ..statistics import P2_METRICS, PAIR_LABELS, distance_bootstrap, interval

HERE = Path(__file__).resolve().parent
CORE_FILES = ['engine.py', 'method.md']


def method_identity():
    return digest({'schema': 'pma_probe2_v1',
                   'files': {name: sha256(HERE/name) for name in CORE_FILES},
                   'science': sha256(ROOT/'science_protocol.json'),
                   'precision': 'FP32 batch1 eval/no_grad TF32 off; FP64 readouts and geometry'})


def verify_extension():
    verify_protocol(science=True)
    manifest = read_json(HERE/'protocol.json')
    for name, checksum in manifest['files'].items():
        checked(HERE/name, checksum)
    if manifest['method_identity'] != method_identity():
        raise ValueError('PMA extension method identity changed')
    return manifest


def pma_state_hash(backbone):
    """Hash everything consumed, including PMA seeds and attention weights."""
    h = hashlib.sha256(); count = 0; has_pma = False
    for key, value in sorted(backbone.state_dict().items()):
        if not key.startswith('global_encoder.'):
            continue
        h.update(key.encode()); h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
        count += 1; has_pma |= '.pma.' in key
    if not count or not has_pma:
        raise ValueError('Missing encoder/PMA state in fingerprint')
    return h.hexdigest()


def readouts(slots):
    """Raw slot averaging, never averaging unit vectors or distances."""
    x = np.asarray(slots, np.float64)
    if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != 64:
        raise ValueError(f'Unexpected PMA array shape: {x.shape}')
    result = [('mean64', -1, x.mean(axis=1))]
    return result


def feature_geometry(features, reference, threshold=1e-12):
    x = np.asarray(features, np.float64); r = np.asarray(reference, np.float64)
    if x.ndim != 2 or r.ndim != 2 or x.shape[1] != r.shape[1]:
        raise ValueError('Readout/reference shape mismatch')
    mean = r.mean(axis=0, dtype=np.float64)
    output = {}
    for mode, values in [('raw', x), ('centered', x-mean)]:
        norms = np.linalg.norm(values, axis=1)
        valid = np.isfinite(values).all(axis=1) & np.isfinite(norms) & (norms > threshold)
        if not valid.all():
            output[mode] = {'status': 'invalid', 'invalid_patient_indices': np.flatnonzero(~valid).tolist(),
                            'reason': 'non-finite feature or vector norm at most threshold'}
            continue
        distance = cosine_from_gram(values @ values.T, threshold)
        upper = distance[np.triu_indices(len(x), 1)]
        output[mode] = {'status': 'valid', 'distance': distance,
                        'degenerate': bool(np.ptp(upper) < 1e-12),
                        'norm_min': float(norms.min()), 'norm_max': float(norms.max())}
    return output, mean


def _encode(backbone, source, indices, expected_slots, device, folder, phase):
    outputs = np.empty((len(indices), expected_slots, 64), np.float32)
    started = time.monotonic()
    with torch.no_grad():
        for j, index in enumerate(indices):
            x = torch.as_tensor(np.array(source[int(index):int(index)+1], copy=True), device=device)
            tokens = backbone.encode_tokens(x)
            slots = backbone.global_encoder.pma(tokens)
            if tuple(slots.shape) != (1, expected_slots, 64) or slots.dtype != torch.float32:
                raise ValueError('PMA extraction returned unexpected shape or dtype')
            outputs[j] = slots[0].cpu().numpy()
            if (j+1) % 64 == 0 or j+1 == len(indices):
                progress = {'phase': phase, 'profiles': j+1, 'total': len(indices),
                            'elapsed_seconds': time.monotonic()-started, 'job': os.environ.get('SLURM_JOB_ID')}
                atomic_json(folder/'progress.json', progress)
                print(progress, flush=True)
    if not np.isfinite(outputs).all():
        raise ValueError('Non-finite PMA outputs; no patients may be omitted')
    return outputs


def extract(arm, step, device='cuda'):
    verify_extension(); storage_guard()
    torch.manual_seed(config()['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    values, patients, panel = load_panel()
    from ..prepare import preparation_signature
    if panel['signature'] != preparation_signature():
        raise ValueError('Prepared cohort/input method identity changed')
    for name, checksum in panel['files'].items():
        checked(ROOT/'prepared'/name, checksum)
    backbone, record, _ = load_encoder(arm, step, 'cpu')
    # Model builders seed their own training configuration; assert inference settings after building.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    slots = config()['arms'][arm]['slots']
    encoder_hash = pma_state_hash(backbone)
    signature = digest({'pma_encoder': encoder_hash, 'slots': slots, 'method': method_identity(),
                        'coad': panel['coad_identity'], 'reference_indices': panel['files']['reference_indices.npy'],
                        'reference_manifest': panel['files']['reference.json']})
    folder = HERE/'features'/signature
    with locked(folder/'extract.lock'):
        if (folder/'done.json').exists():
            done = read_json(folder/'done.json')
            if done['signature'] != signature:
                raise ValueError('PMA feature cache identity mismatch')
            for name, checksum in done['files'].items(): checked(folder/name, checksum)
            return folder, record
        backbone = backbone.to(device); backbone.eval(); backbone.requires_grad_(False)
        if any(p.dtype != torch.float32 for p in backbone.parameters()):
            raise ValueError('PMA extraction requires FP32 checkpoint parameters')
        coad = np.load(ROOT/'prepared/coad_indices.npy')
        ref = np.load(ROOT/'prepared/reference_indices.npy')
        labels = np.array([int(patients[int(i)]['cms'][3:])-1 for i in coad], np.int64)
        if len(coad) != 370 or np.bincount(labels).tolist() != [71, 145, 54, 100] or len(ref) != 1024:
            raise ValueError('Frozen COAD/reference cohort changed')
        train = np.load(DATA/'train.npy', mmap_mode='r')
        start = time.monotonic()
        coad_slots = _encode(backbone, values, coad, slots, device, folder, 'COAD')
        ref_slots = _encode(backbone, train, ref, slots, device, folder, 'ARCHS4 reference')
        if pma_state_hash(backbone) != encoder_hash:
            raise ValueError('Encoder/PMA parameters changed during extraction')
        checked(record['checkpoint'], record['checkpoint_sha256'])
        atomic_npz(folder/'slots.npz', coad=coad_slots, reference=ref_slots, labels=labels,
                   patients=np.array([patients[int(i)]['patient'] for i in coad]), reference_indices=ref)
        atomic_json(folder/'done.json', {'signature': signature, 'pma_encoder_hash': encoder_hash,
                    'method_identity': method_identity(), 'coad_identity': panel['coad_identity'],
                    'source': record, 'slots': slots, 'coad_profiles': 370, 'reference_profiles': 1024,
                    'elapsed_seconds': time.monotonic()-start, 'torch': torch.__version__, 'device': str(device),
                    'device_name': torch.cuda.get_device_name() if str(device).startswith('cuda') else 'CPU',
                    'job': os.environ.get('SLURM_JOB_ID'), 'time': time.time(),
                    'files': {'slots.npz': sha256(folder/'slots.npz')}})
    return folder, record


def analyze_features(folder):
    folder = Path(folder); done = read_json(folder/'done.json')
    for name, checksum in done['files'].items(): checked(folder/name, checksum)
    receipt = read_json(ROOT/'prepared/bootstrap.json')
    checked(ROOT/'prepared/bootstrap.npz', receipt['sha256'])
    weights = np.load(ROOT/'prepared/bootstrap.npz')['coad']
    signature = digest({'features': sha256(folder/'done.json'), 'bootstrap': receipt['signature'],
                        'method': method_identity(), 'statistics': sha256(ROOT/'statistics.py')})
    out = HERE/'analysis'/signature
    with locked(out/'analysis.lock'):
        if (out/'done.json').exists():
            result = read_json(out/'done.json')
            for name, checksum in result['files'].items(): checked(out/name, checksum)
            return out
        data = np.load(folder/'slots.npz'); labels = data['labels']
        reference = {(name, slot): x for name, slot, x in readouts(data['reference'])}
        rows = []; boot = []; arrays = {}; quality = []
        for representation, slot, x in readouts(data['coad']):
            modes, mean = feature_geometry(x, reference[representation, slot], config()['probe']['norm_threshold'])
            key = f'{representation}_{slot}'
            arrays[key+'_reference_mean'] = mean
            for mode, result in modes.items():
                meta = dict(representation=representation, slot_index=slot, dimension=x.shape[1],
                            mode=mode, cohort='full_coad_cms', group='COAD_all', n=len(labels))
                quality.append(dict(meta, **{k:v for k,v in result.items() if k != 'distance'}))
                if result['status'] != 'valid':
                    continue
                distance = result['distance']
                arrays[key+'_'+mode] = distance[np.triu_indices(len(labels))]
                matrix, macro = class_pairs(distance, labels)
                points = np.r_[macro, [matrix[c,e] for c,e in PAIR_LABELS]]
                samples = distance_bootstrap(distance, labels, weights)
                silhouette = float(silhouette_score(distance, labels, metric='precomputed'))
                for metric, point, draws in zip([*P2_METRICS, 'silhouette'], np.r_[points, silhouette],
                                               [*samples.T, np.full(len(weights), np.nan)]):
                    lower, upper = interval(draws)
                    rows.append(dict(meta, metric=metric, value=float(point), lower=lower, upper=upper,
                                     bootstrap_row=len(boot), valid_bootstrap_resamples=int(np.isfinite(draws).sum()),
                                     degenerate=result['degenerate']))
                    boot.append(draws)
        arrays['labels'] = labels; arrays['patients'] = data['patients']
        atomic_npz(out/'distances.npz', **arrays)
        atomic_npz(out/'bootstrap.npz', draws=np.stack(boot))
        atomic_json(out/'summary.json', rows); atomic_json(out/'quality.json', quality)
        atomic_json(out/'done.json', {'signature': signature, 'features': str(folder),
                    'bootstrap_signature': receipt['signature'], 'method_identity': method_identity(),
                    'readouts': len(reference), 'valid_modes': sum(q['status']=='valid' for q in quality),
                    'files': {name: sha256(out/name) for name in
                              ['summary.json', 'quality.json', 'distances.npz', 'bootstrap.npz']}})
    return out


def run(arm, step, device='cuda'):
    start = time.monotonic()
    folder, record = extract(arm, step, device)
    analysis = analyze_features(folder)
    result = {'arm': arm, 'step': step, 'source': record, 'features': str(folder),
              'analysis': str(analysis), 'method_identity': method_identity(),
              'feature_receipt_sha256': sha256(folder/'done.json'),
              'analysis_receipt_sha256': sha256(analysis/'done.json'),
              'elapsed_seconds': time.monotonic()-start, 'time': time.time()}
    atomic_json(HERE/'results'/arm/f'step_{step:06d}'/'done.json', result)
    return result
