"""Resumable 32-patient optimizer updates and verified archived-baseline replay."""
import os
import random
import signal
import time
import numpy as np
import torch
from fdx_pretraining_study.data import BatchOrder
from fdx_pretraining_study.masks import Masks
from .masks import MultiMasks
from .models import build
from .common import ROOT, DATA, config, read_json, checked, sha256, atomic_json, atomic_torch, locked, training_signature, storage_guard
from .inventory import source_record


def recover(order, masks):
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
            'python': random.getstate(), 'numpy': np.random.get_state(),
            'order': order.state_dict(), 'masks': masks.state_dict()}


def restore(state, order, masks):
    torch.set_rng_state(state['torch'])
    if len(state['cuda']) != torch.cuda.device_count():
        raise ValueError('Archived recovery GPU topology differs')
    torch.cuda.set_rng_state_all(state['cuda'])
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    order.load_state_dict(state['order']); masks.load_state_dict(state['masks'])


def step_batch(model, optimizer, values, masks, inspect=False):
    device = next(model.parameters()).device
    model.train()
    x = torch.as_tensor(np.array(values, copy=True), device=device)
    context, targets = [torch.as_tensor(v, device=device) for v in masks.sample(len(x))]
    optimizer.zero_grad(set_to_none=True)
    loss, terms, views = model(x, context, targets)
    norms = []
    if inspect:
        gradients = torch.autograd.grad(loss, views, retain_graph=True)
        norms = [float(g.norm()) for g in gradients]
        if any(not torch.isfinite(g).all() or g.norm() <= 0 for g in gradients):
            raise ValueError('A training view is detached, zero-gradient, or nonfinite')
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config()['training']['grad_clip_norm'], error_if_nonfinite=True)
    if getattr(model, 'target_backbone', None) is not None:
        target_norm = sum(float(p.grad.square().sum()) for p in model.target_backbone.parameters() if p.grad is not None)
        if target_norm <= 0:
            raise ValueError('Separate target encoder is not being trained')
    optimizer.step()
    return {'loss': float(loss.detach()), 'gradient_norm': float(norm),
            **{k: float(v.detach()) for k, v in terms.items()}, 'view_gradient_norms': norms}


def validation(model, values, sampler_class, max_batches=None):
    device = next(model.parameters()).device
    was_training = model.training; model.eval()
    result = {}; count = 0
    try:
        with torch.random.fork_rng(devices=[device.index or 0]), torch.no_grad():
            torch.manual_seed(17)
            sampler = sampler_class(values.shape[1], model.arm, 17)
            for batch, begin in enumerate(range(0, len(values), 32)):
                if max_batches is not None and batch >= max_batches:
                    break
                x = torch.as_tensor(np.array(values[begin:begin+32], copy=True), device=device)
                c, t = [torch.as_tensor(v, device=device) for v in sampler.sample(len(x), count=False)]
                loss, terms, _ = model(x, c, t)
                for k, v in {'loss': loss, **terms}.items():
                    if not torch.isfinite(v):
                        raise ValueError('Nonfinite validation score')
                    result[k] = result.get(k, 0.) + float(v) * len(x)
                count += len(x)
    finally:
        model.train(was_training)
    return {k: v/count for k, v in result.items()} | {'samples': count}


def equal_state(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) == type(b) and len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return a == b


def train(arm_id, minutes=240):
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Training requires exactly one A100 and global batch 32')
    cfg = config(); arm = cfg['arms'][arm_id]
    folder = ROOT / 'runs' / arm_id
    with locked(folder / 'training.lock'):
        sig = training_signature(arm_id)
        receipt = read_json(DATA / 'data.json')
        checked(DATA / 'train.npy', receipt['files']['train.npy'])
        checked(DATA / 'val.npy', receipt['files']['val.npy'])
        train_data = np.load(DATA / 'train.npy', mmap_mode='r')
        val_data = np.load(DATA / 'val.npy', mmap_mode='r')
        model, optimizer = build(arm_id)
        sampler_type = Masks if arm.get('legacy') else MultiMasks
        masks = sampler_type(train_data.shape[1], model.arm if arm.get('legacy') else arm, 0)
        order = BatchOrder(len(train_data), 32, 0)
        latest = folder / 'recovery/latest.pt'
        step, history, last = 0, [], None
        saved = None
        if latest.exists():
            try:
                ready = read_json(folder / 'recovery/latest.json')
                checked(latest, ready['sha256'])
                saved = torch.load(latest, map_location='cpu', weights_only=False)
            except (ValueError, OSError, RuntimeError, EOFError):
                previous = folder / 'recovery/previous.pt'
                ready = read_json(folder / 'recovery/previous.json')
                checked(previous, ready['sha256'])
                saved = torch.load(previous, map_location='cpu', weights_only=False)
                atomic_json(folder / 'recovery/fallback.json', {'step': saved['step'], 'time': time.time()})
            if saved['training_signature'] != sig:
                raise ValueError('Training implementation/configuration changed since recovery')
        elif arm.get('legacy'):
            source = source_record(arm_id, 0)
            checked(source['checkpoint'], source['checkpoint_sha256'])
            saved = torch.load(source['checkpoint'], map_location='cpu', weights_only=False)
            atomic_json(folder / 'replay_source.json', source)
        if saved is not None:
            model.load_state_dict(saved['training_state_dict'], strict=True)
            optimizer.load_state_dict(saved['optimizer_state_dict'])
            restore(saved['recovery_state'], order, masks)
            step = saved['step']; history = saved.get('axis_history', [])
            last = saved.get('last_training_metrics')
        replacement = (folder / 'replacement.json').exists()
        replay = bool(arm.get('legacy') and not replacement)
        target = 3600 if replay else 36000
        stopped = []; started = time.monotonic()
        signal.signal(signal.SIGUSR1, lambda *_: stopped.append(True))
        signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))
        atomic_json(folder / 'software.json', {'torch': torch.__version__, 'cuda': torch.version.cuda,
                    'gpu': torch.cuda.get_device_name(), 'job': os.environ.get('SLURM_JOB_ID'),
                    'training_signature': sig, 'target_stop_gradient': False, 'ema': False})

        def payload():
            return {'format': 'fdx_axis_training_v1', 'arm': arm_id, 'seed': 0, 'step': step,
                    'training_signature': sig, 'model_config': cfg['model_config'], 'arm_config': arm,
                    'model_state_dict': model.backbone.state_dict(), 'training_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(), 'recovery_state': recover(order, masks),
                    'axis_history': history, 'last_training_metrics': last, 'mask_statistics': masks.summary()}

        def save_recovery():
            latest.parent.mkdir(parents=True, exist_ok=True)
            if latest.exists():
                previous = latest.parent / 'previous.pt'
                temp = latest.parent / f'.previous.{os.getpid()}.tmp'
                os.link(latest, temp); os.replace(temp, previous)
                atomic_json(latest.parent / 'previous.json', read_json(latest.parent / 'latest.json'))
            atomic_torch(latest, payload())
            atomic_json(latest.parent / 'latest.json', {'step': step, 'sha256': sha256(latest), 'training_signature': sig})

        def snapshot():
            target_dir = folder / 'checkpoints' / f'step_{step:06d}'
            if (target_dir / 'ready.json').exists():
                published = read_json(target_dir / 'ready.json')
                if published['training_signature'] != sig:
                    raise ValueError('A different trajectory already occupies this checkpoint identity')
                checked(target_dir / 'checkpoint.pt', published['files']['checkpoint.pt'])
                return
            storage_guard()
            score = validation(model, val_data, sampler_type)
            history.append({'step': step, 'validation': score, 'train_last': last})
            atomic_torch(target_dir / 'checkpoint.pt', payload())
            atomic_json(target_dir / 'ready.json', {'arm': arm_id, 'step': step, 'training_signature': sig,
                        'files': {'checkpoint.pt': sha256(target_dir / 'checkpoint.pt')}})
            save_recovery()
            print({'arm': arm_id, 'step': step, 'validation': score}, flush=True)

        if step in cfg['checkpoint_steps']:
            snapshot()
        while step < target:
            last = step_batch(model, optimizer, train_data[order.next()], masks, inspect=(step == 0))
            step += 1
            if step in cfg['checkpoint_steps']:
                snapshot()
            if step % 100 == 0:
                atomic_json(folder / 'progress.json', {'arm': arm_id, 'step': step, 'target': target,
                            'job': os.environ.get('SLURM_JOB_ID'), 'time': time.time(), 'last': last})
                print(arm_id, step, last, flush=True)
            if step % 500 == 0:
                save_recovery()
            if stopped or time.monotonic()-started > (minutes-5)*60:
                save_recovery()
                return {'arm': arm_id, 'step': step, 'yielded': True}
        if replay:
            anchor = source_record(arm_id, 3600)
            checked(anchor['checkpoint'], anchor['checkpoint_sha256'])
            original = torch.load(anchor['checkpoint'], map_location='cpu', weights_only=False)
            training_equal = equal_state(model.state_dict(), original['training_state_dict'])
            optimizer_equal = equal_state(optimizer.state_dict(), original['optimizer_state_dict'])
            recovery_equal = equal_state(recover(order, masks), original['recovery_state'])
            result = {'anchor': anchor, 'step': step, 'training_equal': training_equal,
                      'optimizer_equal': optimizer_equal, 'recovery_equal': recovery_equal}
            if training_equal and optimizer_equal and recovery_equal:
                atomic_json(folder / 'replay_verified.json', result)
                atomic_json(folder / 'done.json', {'arm': arm_id, 'replay_verified': True, 'required_step_added': 1800})
                return result
            atomic_json(folder / 'replacement.json', dict(result, reason='Exact archived replay differs; use complete replacement trajectory'))
            print({'arm': arm_id, 'replacement_required': True, **result}, flush=True)
            # Recovery and its 0/1800/3600 publications are already one consistent trajectory.
            return dict(result, replacement_required=True)
        atomic_json(folder / 'done.json', {'arm': arm_id, 'step': step, 'training_signature': sig})
        return {'arm': arm_id, 'step': step, 'done': True}
