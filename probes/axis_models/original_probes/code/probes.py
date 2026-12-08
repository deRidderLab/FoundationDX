"""Stream patient-specific gene neighborhoods and full-token COAD geometry."""
import hashlib
import os
import shutil
import time
import numpy as np
import torch
from sklearn.metrics import silhouette_score
from .common import ROOT, REPO, DATA, config, read_json, checked, sha256, digest, probe_method_signature, probe2_method_signature, atomic_json, atomic_npz, locked, storage_guard
from .models import build
from .prepare import load_panel
from .inventory import require_source
from .math import collection_pathway_counts, token_grams, cosine_from_gram, class_pairs


def token_state_hash(backbone):
    h = hashlib.sha256()
    count = 0
    for key, value in sorted(backbone.state_dict().items()):
        if not key.startswith('global_encoder.') or '.pma.' in key:
            continue
        h.update(key.encode()); h.update(str(value.dtype).encode()); h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes()); count += 1
    if count == 0:
        raise ValueError('Empty token-encoder fingerprint')
    return h.hexdigest()


def load_encoder(arm, step, device):
    record = require_source(arm, step)
    model, _ = build(arm, device=device)
    value = torch.load(record['checkpoint'], map_location='cpu', weights_only=False)
    model.backbone.load_state_dict(value['model_state_dict'], strict=True)
    backbone = model.backbone
    backbone.eval(); backbone.requires_grad_(False)
    return backbone, record, token_state_hash(backbone)


def probe_signature(encoder_hash, panel):
    return digest({'tokens': encoder_hash, 'panel': panel['signature'], 'panel_files': panel['files'],
                   'method_signature': probe_method_signature(),
                   'pathways': sha256(ROOT / 'prepared/pathways.npz')})


def coad_signature(encoder_hash, panel):
    return digest({'tokens':encoder_hash,'coad_identity':panel['coad_identity'],
                   'reference':panel['files']['reference_indices.npy'],
                   'reference_manifest':panel['files']['reference.json'],
                   'method':probe2_method_signature()})


def coad_cache(encoder_hash, panel):
    signature=coad_signature(encoder_hash,panel); folder=ROOT/'probe2_cache'/signature
    path=folder/'done.json'
    if path.exists():
        done=read_json(path)
        if done['signature']!=signature or done['method_signature']!=probe2_method_signature():
            raise ValueError('COAD cache provenance changed')
        for name,checksum in done['files'].items():checked(folder/name,checksum)
    return folder,path.exists()


def publish_coad_cache(folder, encoder_hash, panel, provenance):
    destination,_=coad_cache(encoder_hash,panel)
    with locked(destination/'coad.lock'):
        if (destination/'done.json').exists():return destination
        for name in ['coad_distances.npz','coad_summary.json']:
            shutil.copy2(folder/name,destination/name)
        atomic_json(destination/'done.json',{'signature':coad_signature(encoder_hash,panel),
                    'token_encoder_hash':encoder_hash,'method_signature':probe2_method_signature(),
                    'coad_identity':panel['coad_identity'],'reference_sha256':panel['files']['reference_indices.npy'],
                    'provenance':provenance,'time':time.time(),
                    'files':{name:sha256(destination/name) for name in ['coad_distances.npz','coad_summary.json']}})
    return destination


def reference_mean(backbone, device):
    train = np.load(DATA / 'train.npy', mmap_mode='r')
    indices = np.load(ROOT / 'prepared/reference_indices.npy')
    total = torch.zeros((train.shape[1], config()['model_config']['d_model']), dtype=torch.float64, device=device)
    with torch.no_grad():
        for index in indices:
            x = torch.as_tensor(np.array(train[index:index+1], copy=True), device=device)
            total += backbone.encode_tokens(x)[0].to(torch.float64)
    return total / len(indices)


def probe(arm, step, device='cuda', max_patients=None):
    if max_patients is not None:
        raise ValueError('Scientific probe panels cannot be silently reduced; use pilot instead')
    values, patients, panel = load_panel()
    from .prepare import preparation_signature
    if panel['signature'] != preparation_signature():
        raise ValueError('Prepared inputs do not match the registered probe method')
    for name, checksum in panel['files'].items():
        checked(ROOT / 'prepared' / name, checksum)
    source, record, encoder_hash = load_encoder(arm, step, device)
    sig = probe_signature(encoder_hash, panel)
    method_signature=probe_method_signature()
    cache = ROOT / 'probe_cache' / sig
    result = ROOT / 'results' / arm / f'step_{step:06d}'
    with locked(cache / 'probe.lock'):
        done_path = cache / 'done.json'
        if done_path.exists():
            done = read_json(done_path)
            for name, checksum in done['files'].items():
                checked(cache / name, checksum)
        else:
            storage_guard(); started = time.monotonic()
            cfg = config()['probe']
            coad = np.load(ROOT / 'prepared/coad_indices.npy')
            coad_lookup = {int(p): i for i, p in enumerate(coad)}
            labels = np.array([int(patients[int(i)]['cms'][3:])-1 for i in coad], np.int64)
            from .pathways import load_pathways
            membership,collections,pathway_names=load_pathways()
            if membership.shape != (sum(panel['pathways'].values()), values.shape[1]):
                raise ValueError('Pathway mapping dimensions changed')
            membership_devices={name:torch.as_tensor(membership[collections==name],device=device)
                                for name in np.unique(collections)} if str(device).startswith('cuda') else None
            hits = np.zeros((len(patients), len(membership)), np.float64)
            counts = np.zeros_like(hits, dtype=np.int64); chance = np.zeros_like(hits)
            qc = []; audit = []
            saved_coad,reuse_coad=coad_cache(encoder_hash,panel)
            mean = None if reuse_coad else reference_mean(source, device)
            coad_tokens = None if reuse_coad else torch.empty((len(coad), values.shape[1], config()['model_config']['d_model']),
                                                            dtype=torch.float32, device=device)
            for i, patient in enumerate(patients):
                with torch.no_grad():
                    x = torch.as_tensor(np.array(values[i:i+1], copy=True), device=device)
                    tokens = source.encode_tokens(x)[0]
                    if not torch.isfinite(tokens).all():
                        raise ValueError('Nonfinite patient gene tokens')
                    if coad_tokens is not None and i in coad_lookup:
                        coad_tokens[coad_lookup[i]].copy_(tokens)
                    hit, count, expected, details = collection_pathway_counts(tokens, membership, collections,
                        cfg['neighbor_k'], cfg['query_block'], cfg['norm_threshold'], membership_devices=membership_devices)
                hits[i], counts[i], chance[i] = hit, count, expected
                qc.append({'collections':{name:{k:v for k,v in q.items() if k!='audit'}
                                          for name,q in details['collections'].items()}})
                if i < 2:
                    audit.append({'patient': patient['patient'], **details})
                if (i+1) % 32 == 0:
                    atomic_json(cache / 'progress.json', {'arm': arm, 'step': step, 'patients': i+1,
                                'total': len(patients), 'elapsed_seconds': time.monotonic()-started,
                                'job': os.environ.get('SLURM_JOB_ID')})
                    print({'arm': arm, 'step': step, 'patients': i+1}, flush=True)
            atomic_npz(cache / 'pathway.npz', hits=hits, counts=counts, chance=chance,
                       collections=collections,pathway_names=pathway_names)
            atomic_json(cache / 'gene_quality.json', {'patients': qc, 'audit': audit})
            if reuse_coad:
                for name in ['coad_distances.npz','coad_summary.json']:
                    shutil.copy2(saved_coad/name,cache/name)
            else:
                with torch.no_grad():
                    raw_gram, centered_gram = token_grams(coad_tokens, mean, cfg['kernel_chunk'])
                raw = cosine_from_gram(raw_gram, cfg['norm_threshold'])
                centered = cosine_from_gram(centered_gram, cfg['norm_threshold'])
                # Independent explicit flattened reference on five patient pairs.
                small = coad_tokens[:5].cpu().numpy().astype(np.float64).reshape(5, -1)
                explicit = small @ small.T
                if not np.allclose(raw_gram[:5, :5], explicit, rtol=2e-12, atol=2e-8):
                    raise ValueError('Full token Gram matrix failed explicit FP64 check')
                triangle = np.triu_indices(len(coad))
                atomic_npz(cache / 'coad_distances.npz', raw=raw[triangle], centered=centered[triangle],
                           labels=labels, patients=np.array([patients[int(i)]['patient'] for i in coad]),
                           reference_mean=mean.cpu().numpy())
                stats = {}
                for name, d in [('raw', raw), ('centered', centered)]:
                    matrix, macro = class_pairs(d, labels)
                    stats[name] = {'matrix': matrix.tolist(), 'within': float(macro[0]),
                                   'between': float(macro[1]), 'gap': float(macro[2]),
                                   'silhouette': float(silhouette_score(d, labels, metric='precomputed')),
                                   'degenerate': bool(np.max(d) < 1e-12)}
                atomic_json(cache / 'coad_summary.json', stats)
                saved_coad=publish_coad_cache(cache,encoder_hash,panel,{'source':record,'computed_with_probe_signature':sig})
            checked(record['checkpoint'], record['checkpoint_sha256'])
            done = {'signature': sig, 'token_encoder_hash': encoder_hash, 'source': record,
                    'probe2_signature':coad_signature(encoder_hash,panel),'probe2_cache':str(saved_coad),
                    'probe2_reused':reuse_coad,'method_signature':method_signature,
                    'patients': len(patients), 'coad': len(coad),
                    'pathways': {str(c):int((collections==c).sum()) for c in np.unique(collections)},
                    'reference_profiles': cfg['reference_profiles'], 'elapsed_seconds': time.monotonic()-started,
                    'torch': torch.__version__, 'device': str(device), 'time': time.time(),
                    'files': {p.name: sha256(p) for p in cache.iterdir()
                              if p.is_file() and p.name not in ['probe.lock', 'done.json', 'progress.json']}}
            atomic_json(done_path, done)
        # Every alias retains the own arm/age/source rather than inheriting another identity.
        if method_signature!=probe_method_signature():
            raise ValueError('Probe implementation changed during extraction')
        atomic_json(result / 'done.json', {'arm': arm, 'step': step, 'source': record,
                    'signature': sig, 'cache': str(cache), 'token_encoder_hash': encoder_hash,
                    'panel_signature': panel['signature'], 'method_signature': method_signature, 'time': time.time()})
    return read_json(result / 'done.json')


def expression_control():
    values, patients, panel = load_panel()
    coad = np.load(ROOT / 'prepared/coad_indices.npy')
    labels = np.array([int(patients[int(i)]['cms'][3:])-1 for i in coad], np.int64)
    train = np.load(DATA / 'train.npy', mmap_mode='r')
    ref = np.load(ROOT / 'prepared/reference_indices.npy')
    mean = np.mean(train[ref].astype(np.float64), axis=0)
    x = np.asarray(values[coad], np.float64)
    folder = ROOT / 'controls/expression'
    triangle = np.triu_indices(len(coad))
    raw = cosine_from_gram(x @ x.T); y = x - mean
    centered = cosine_from_gram(y @ y.T)
    atomic_npz(folder / 'coad_distances.npz', raw=raw[triangle], centered=centered[triangle], labels=labels)
    stats = {}
    for name, distance in [('raw', raw), ('centered', centered)]:
        matrix, macro = class_pairs(distance, labels)
        stats[name] = {'matrix': matrix.tolist(), 'within': float(macro[0]), 'between': float(macro[1]),
                       'gap': float(macro[2]), 'silhouette': float(silhouette_score(distance, labels, metric='precomputed'))}
    atomic_json(folder / 'coad_summary.json', stats)
    atomic_json(folder / 'done.json', {'panel': panel['signature'], 'files':
                {p.name: sha256(p) for p in folder.iterdir() if p.is_file() and p.name != 'done.json'}})
    return stats
