"""Matched updates and deterministic validation for the new objective comparison."""
import random

import numpy as np
import torch

from fdx_pretraining_study.masks import Masks
from .common import config
from .model import AttentionSSL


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
    model = AttentionSSL(cfg["model_config"], cfg["arms"][arm_name], cfg["loss"],
                         cfg["training"]["activation_checkpointing"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"],
                                 weight_decay=cfg["training"]["weight_decay"])
    return model, optimizer


def weighted_gradients(model, terms):
    cfg = model.loss_config
    objective = model.arm["objective"]
    weights = {"alignment": cfg["pooled_weight"] if objective in ("hybrid", "conditioned_hybrid") else 0.,
               "sigreg": cfg["sigreg_weight"] if objective != "recon_only" else 0.,
               "auxiliary": cfg["auxiliary_weight"]}
    parameters = [p for p in model.backbone.parameters() if p.requires_grad]
    result = {}
    for name, term in terms.items():
        if weights[name] == 0 or not term.requires_grad:
            result[name] = 0.
            continue
        grads = torch.autograd.grad(term * weights[name], parameters, retain_graph=True, allow_unused=True)
        result[name] = float(sum(g.detach().double().square().sum() for g in grads if g is not None).sqrt())
    return result


def train_step(model, optimizer, values, sampler, inspect_gradients=False):
    model.train()
    device = next(model.parameters()).device
    x = torch.as_tensor(np.array(values, copy=True), device=device)
    context, target = [torch.as_tensor(v, device=device) for v in sampler.sample(len(x))]
    optimizer.zero_grad(set_to_none=True)
    loss, terms, views = model(x, context, target)
    details = {}
    if inspect_gradients:
        gradients = torch.autograd.grad(loss, views, retain_graph=True)
        details["view_gradient_norms"] = [float(g.norm()) for g in gradients]
        if not all(torch.isfinite(g).all() and g.norm() > 0 for g in gradients):
            raise ValueError("Nonfinite or missing shared-gradient branch")
        details["weighted_backbone_gradient_norms"] = weighted_gradients(model, terms)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training objective")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config()["training"]["grad_clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    return {"loss": float(loss.detach()), **{key: float(value.detach()) for key, value in terms.items()},
            "gradient_norm": float(grad_norm), **details}


def validate(model, values, max_batches=None):
    if len(values) == 0 or (max_batches is not None and max_batches <= 0):
        raise ValueError("Validation requires at least one nonempty batch")
    cfg = config()
    training = model.training
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == "cuda" else []
    total, count = {}, 0
    model.eval()
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(17)
            sampler = Masks(values.shape[1], model.arm, 17)
            for batch, begin in enumerate(range(0, len(values), cfg["training"]["batch_size"])):
                if max_batches is not None and batch >= max_batches:
                    break
                x = torch.as_tensor(np.array(values[begin:begin + cfg["training"]["batch_size"]], copy=True), device=device)
                context, target = [torch.as_tensor(v, device=device) for v in sampler.sample(len(x), count=False)]
                loss, terms, views = model(x, context, target)
                diagnostics = model.latent_diagnostics(*views, context, target)
                for name, value in {"loss": loss, **terms, **diagnostics}.items():
                    value = torch.as_tensor(value)
                    if not torch.isfinite(value):
                        raise ValueError("Nonfinite validation component")
                    total[name] = total.get(name, 0.) + float(value) * len(x)
                count += len(x)
    finally:
        model.train(training)
    return {name: value / count for name, value in total.items()} | {"samples": count}


def recovery_state(order, masks):
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(), "python": random.getstate(),
            "order": order.state_dict(), "masks": masks.state_dict()}


def restore_state(state, order, masks):
    torch.set_rng_state(state["torch"])
    if len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("Saved GPU topology differs")
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    order.load_state_dict(state["order"])
    masks.load_state_dict(state["masks"])
