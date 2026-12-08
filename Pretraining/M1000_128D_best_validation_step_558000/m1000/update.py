"""Unchanged RNG recovery and optimizer update from the trained source."""
import random
import numpy as np
import torch

_ACTIVE_CONFIG=None

def set_config(value):
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG=value

def config():
    if _ACTIVE_CONFIG is None:
        raise RuntimeError("Set the training configuration before taking an update")
    return _ACTIVE_CONFIG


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

