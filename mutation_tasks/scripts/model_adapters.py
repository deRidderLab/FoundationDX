#!/usr/bin/env python3
"""Model adapters for frozen Figure 2 representation extraction."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from common import derive_gene_order_from_source


def _torch():
    import torch

    return torch


def validate_device(device: str) -> str:
    torch = _torch()
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device was selected but is not visible to this process. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}; "
            "check the Slurm GPU allocation and per-process GPU assignment."
        )
    return device


def load_checkpoint(path: str | Path):
    torch = _torch()
    # Load on CPU first. Some checkpoints were saved from CUDA tensors, and
    # deserializing directly to cuda can fail if a child process was assigned an
    # invalid CUDA_VISIBLE_DEVICES value before the model is moved.
    return torch.load(path, map_location=torch.device("cpu"))


def read_gene_order(path: str | None, expression_genes: list[str]) -> list[str] | None:
    if path is None:
        return None
    if path == "__expression_genes__":
        return list(expression_genes)
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def resolve_gene_order(cfg: dict[str, Any], expression_genes: list[str]) -> list[str] | None:
    if cfg.get("gene_order_source"):
        return derive_gene_order_from_source(cfg["gene_order_source"], expression_genes)
    return read_gene_order(cfg.get("gene_order_path"), expression_genes)


class RepresentationAdapter:
    name: str
    family: str
    supports_tokens: bool
    supports_native: bool
    gene_order: list[str] | None

    def token_embeddings(self, x_np: np.ndarray, batch_size: int, dtype: str):
        raise NotImplementedError

    def native_embeddings(self, x_np: np.ndarray, batch_size: int) -> np.ndarray:
        raise NotImplementedError


class GeneAutoencoderAdapter(RepresentationAdapter):
    def __init__(self, cfg: dict[str, Any], device: str, expression_genes: list[str]):
        device = validate_device(device)
        torch = _torch()
        import torch.nn as nn

        class GeneAutoencoder(nn.Module):
            def __init__(self, num_genes: int, hidden_dim: int, latent_dim: int, dropout: float):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(num_genes, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, latent_dim),
                    nn.ReLU(),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(latent_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, num_genes),
                )

            def forward(self, x):
                return self.decoder(self.encoder(x))

        ckpt = load_checkpoint(cfg["checkpoint"])
        sd_full = ckpt.get("state_dict", ckpt)
        key = "model.encoder.0.weight"
        if key not in sd_full:
            key = "encoder.0.weight"
        if key not in sd_full:
            raise KeyError(f"Cannot infer autoencoder input dimension from {cfg['checkpoint']}")
        n_genes = int(sd_full[key].shape[1])
        self.gene_order = resolve_gene_order(cfg, expression_genes)
        if self.gene_order is None:
            raise ValueError(
                f"{cfg['name']}: autoencoder gene order must be explicit; set gene_order_path or gene_order_source"
            )
        if len(self.gene_order) != n_genes:
            raise ValueError(f"{cfg['name']}: gene order has {len(self.gene_order)} genes but checkpoint has {n_genes}")
        self.model = GeneAutoencoder(
            n_genes,
            int(cfg["hidden_dim"]),
            int(cfg["latent_dim"]),
            float(cfg["dropout"]),
        ).to(device)
        sd = {k.replace("model.", ""): v for k, v in sd_full.items() if k.startswith("model.")}
        if not sd:
            sd = sd_full
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.device = device
        self.name = cfg["name"]
        self.family = cfg["family"]
        self.supports_tokens = False
        self.supports_native = True

    def native_embeddings(self, x_np: np.ndarray, batch_size: int) -> np.ndarray:
        torch = _torch()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(x_np), batch_size):
                xb = torch.from_numpy(x_np[start : start + batch_size]).float().to(self.device)
                chunks.append(self.model.encoder(xb).detach().cpu().numpy())
        return np.concatenate(chunks, axis=0)


def load_adapter(model_cfg: dict[str, Any], device: str, expression_genes: list[str]) -> RepresentationAdapter:
    if model_cfg["family"] == "autoencoder":
        return GeneAutoencoderAdapter(model_cfg, device, expression_genes)
    raise ValueError(f"Model family {model_cfg['family']} is handled by a separate runner or is unsupported")
