"""Unchanged SIGReg and predictor definitions from the trained source."""
from __future__ import annotations
from typing import Any


def make_predictor(d_model: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Linear(d_model, 2 * d_model),
        nn.GELU(),
        nn.Linear(2 * d_model, d_model),
    )



def _sigreg_all_reduce_mean(x):
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return x
    try:
        from torch.distributed.nn import ReduceOp
        from torch.distributed.nn import all_reduce as functional_all_reduce

        return functional_all_reduce(x, ReduceOp.AVG)
    except Exception:
        y = x.clone()
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        return y / dist.get_world_size()



def _sigreg_world_size() -> int:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return int(dist.get_world_size())
    return 1



def sigreg_loss(z, loss_cfg: dict[str, Any]):
    import torch

    if z.ndim < 2:
        raise ValueError(f"SIGReg expects at least 2 dimensions, got shape={tuple(z.shape)}")
    if z.ndim != 2:
        z = z.reshape(-1, z.shape[-1])
    n_samples = int(z.shape[-2])
    if n_samples == 0:
        return z.sum() * 0.0

    t_max = float(loss_cfg.get("sigreg_t_max", 3.0))
    n_points = int(loss_cfg.get("sigreg_n_points", 17))
    num_slices = int(loss_cfg.get("sigreg_num_slices", 256))
    if n_points < 3 or n_points % 2 != 1:
        raise ValueError(f"sigreg_n_points must be an odd integer >= 3, got {n_points}")
    if num_slices < 1:
        raise ValueError(f"sigreg_num_slices must be >= 1, got {num_slices}")

    math_dtype = torch.float32 if z.dtype in (torch.float16, torch.bfloat16) else z.dtype
    z = z.to(math_dtype)
    t = torch.linspace(0.0, t_max, n_points, device=z.device, dtype=math_dtype)
    dt = t_max / float(n_points - 1)
    weights = torch.full((n_points,), 2.0 * dt, device=z.device, dtype=math_dtype)
    weights[[0, -1]] = dt
    phi = torch.exp(-0.5 * t.square())
    weights = weights * phi

    directions = torch.randn((z.shape[-1], num_slices), device=z.device, dtype=math_dtype)
    directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-12)
    projected = z @ directions
    x_t = projected.unsqueeze(-1) * t
    cos_mean = _sigreg_all_reduce_mean(torch.cos(x_t).mean(dim=-3))
    sin_mean = _sigreg_all_reduce_mean(torch.sin(x_t).mean(dim=-3))
    err = (cos_mean - phi).square() + sin_mean.square()
    stats = (err @ weights) * n_samples * _sigreg_world_size()
    clip_value = loss_cfg.get("sigreg_clip_value")
    if clip_value is not None:
        stats = torch.where(stats < float(clip_value), torch.zeros_like(stats), stats)
    return stats.mean()

