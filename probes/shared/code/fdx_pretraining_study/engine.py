"""Single-GPU global batch, deterministic validation and complete recovery state."""
import random

import numpy as np
import torch

from .common import config
from .masks import Masks
from .model import StudyModel, gradient_contributions


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def build(arm_name, seed, device="cuda"):
    cfg = config()
    setup(seed)
    model = StudyModel(cfg["model_config"], cfg["arms"][arm_name], cfg["loss"],
                       cfg["training"]["activation_checkpointing"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    return model, optimizer


def train_step(model, optimizer, values, sampler, inspect_gradients=False):
    model.train()
    device = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(values), device=device)
    context, target = [torch.as_tensor(v, device=device) for v in sampler.sample(len(x))]
    optimizer.zero_grad(set_to_none=True)
    loss, terms, views = model(x, context, target)
    details = {}
    if inspect_gradients:
        gradients = torch.autograd.grad(loss, views, retain_graph=True)
        details["view_gradient_norms"] = [float(g.norm()) for g in gradients]
        if not all(torch.isfinite(g).all() and g.norm() > 0 for g in gradients):
            raise ValueError("Target/context gradient branch is absent or nonfinite")
        details["weighted_backbone_gradient_norms"] = gradient_contributions(model, terms)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config()["training"]["grad_clip_norm"], error_if_nonfinite=True)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite objective")
    optimizer.step()
    return {"loss": float(loss.detach()), **{name: float(value.detach()) for name, value in terms.items()},
            "gradient_norm": float(norm), **details}


def validate(model, values, max_batches=None):
    cfg = config()
    was_training = model.training
    device = next(model.parameters()).device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    total, count = {}, 0
    model.eval()
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(17)
            sampler = Masks(values.shape[1], model.arm, 17)
            batch_size = cfg["training"]["batch_size"]
            for batch, begin in enumerate(range(0, len(values), batch_size)):
                if max_batches is not None and batch >= max_batches:
                    break
                x = torch.as_tensor(np.array(values[begin:begin + batch_size], copy=True), device=device)
                context, target = [torch.as_tensor(v, device=device) for v in sampler.sample(len(x), count=False)]
                loss, terms, _ = model(x, context, target)
                for key, value in {"loss": loss, **terms}.items():
                    if not torch.isfinite(value):
                        raise ValueError("Nonfinite validation objective")
                    total[key] = total.get(key, 0.) + float(value) * len(x)
                count += len(x)
    finally:
        model.train(was_training)
    return {name: value / count for name, value in total.items()} | {"samples": count}


def recovery_state(order, sampler):
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
            "python": random.getstate(), "numpy": np.random.get_state(),
            "order": order.state_dict(), "masks": sampler.state_dict()}


def restore_state(saved, order, sampler):
    torch.set_rng_state(saved["torch"])
    if len(saved["cuda"]) != torch.cuda.device_count():
        raise ValueError("Recovery GPU topology changed")
    if saved["cuda"]:
        torch.cuda.set_rng_state_all(saved["cuda"])
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    order.load_state_dict(saved["order"])
    sampler.load_state_dict(saved["masks"])
