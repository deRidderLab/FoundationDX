"""Exact native normalization and matched frozen trained/untrained encoders."""
from pathlib import Path
import sys
import os
import numpy as np
from .core import ROOT, BUNDLE, config, read_json, sha256, record, atomic_json, complete, is_complete, digest


def genes():
    return (BUNDLE / 'metadata/gene_names.txt').read_text().splitlines()


def statistics():
    s = read_json(BUNDLE / 'metadata/preprocessing.json')['standardization']
    return np.asarray(s['mean'], np.float64), np.asarray(s['std'], np.float64)


def native_affine(values):
    x = np.asarray(values, np.float32)
    mean, std = statistics()
    if x.ndim != 2 or x.shape[1] != len(mean) or np.isinf(x).any():
        raise ValueError('Expected finite-or-missing input in the declared native log/transformed coordinate')
    y = ((x.astype(np.float64) - mean) / std).astype(np.float32)
    y[np.isnan(x)] = 0.0
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite native standardized expression')
    return y


def model_class():
    sys.path.insert(0, str(BUNDLE))
    from m1000.model import AxisSSL, setup
    import m1000.model as module
    if not Path(module.__file__).resolve().is_relative_to(BUNDLE):
        raise RuntimeError('Wrong M1000 model module imported')
    return AxisSSL, setup


def fresh_epoch0():
    AxisSSL, setup = model_class()
    cfg = read_json(BUNDLE / 'config.json')
    setup(cfg['seed'])
    model = AxisSSL(cfg['model_config'], cfg['arm_config'], cfg['loss'], cfg['training']['activation_checkpointing'])
    return model.float().eval().requires_grad_(False)


class Encoder:
    def __init__(self, state, device):
        import torch
        from .core import seed_everything
        seed_everything(0)
        AxisSSL, _ = model_class()
        cfg = read_json(BUNDLE / 'config.json')
        records = read_json(ROOT / 'provenance/encoders.json')
        from .core import check_record
        source = check_record(records[state])
        saved = torch.load(source, map_location='cpu', weights_only=True)
        self.model = AxisSSL(cfg['model_config'], cfg['arm_config'], cfg['loss'], False)
        self.model.load_state_dict(saved['training_state_dict'], strict=True)
        self.model.float().to(device).eval().requires_grad_(False)
        self.state, self.device = state, device
        self.source_hash = records[state]['sha256']
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def extract(self, values, ids, directory, context):
        import torch
        directory = Path(directory)
        x = native_affine(values)
        input_hash = __import__('hashlib').sha256(x.tobytes()).hexdigest()
        identity = digest({'encoder': self.source_hash, 'input': input_hash, 'ids': list(ids), 'context': context})
        if is_complete(directory, identity):
            return {k: np.load(directory / f'{k}.npy', mmap_mode='r') for k in ['tokens','mean','max']}
        directory.mkdir(parents=True, exist_ok=True)
        n, g = x.shape
        tmp = directory / '.tokens.partial.npy'
        tokens = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=(n,g,128))
        means = np.empty((n,128), np.float32)
        maxima = np.empty((n,128), np.float32)
        for begin in range(0,n,config()['token_batch_size']):
            end = min(n,begin+config()['token_batch_size'])
            with torch.inference_mode():
                t = self.model.backbone.encode_tokens(torch.from_numpy(x[begin:end].copy()).to(self.device))
                if tuple(t.shape) != (end-begin,g,128) or not torch.isfinite(t).all():
                    raise RuntimeError('Invalid contextual M1000 tokens')
                # All three heads consume the same frozen FP16-storage tokens.
                a = t.cpu().numpy().astype(np.float16)
                if not np.isfinite(a).all():raise ValueError('Token overflow in FP16 storage')
                tokens[begin:end] = a
                means[begin:end] = a.astype(np.float32).mean(axis=1)
                maxima[begin:end] = a.max(axis=1).astype(np.float32)
        tokens.flush(); del tokens
        os.replace(tmp, directory / 'tokens.npy')
        np.save(directory / 'mean.npy', means); np.save(directory / 'max.npy', maxima)
        atomic_json(directory / 'audit.json', {'ids': list(ids), 'input_sha256': input_hash,
                    'encoder_sha256': self.source_hash, 'state': self.state, 'context': context,
                    'missing_values': int(np.isnan(values).sum()), 'shape': [n,g,128],
                    'normalization': config()['native_normalization'], 'inference_dtype':'float32','storage_dtype':'float16'})
        complete(directory, identity, [directory/f'{k}.npy' for k in ['tokens','mean','max']]+[directory/'audit.json'])
        return {k: np.load(directory/f'{k}.npy', mmap_mode='r') for k in ['tokens','mean','max']}
