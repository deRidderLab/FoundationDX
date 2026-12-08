#!/usr/bin/env python3
"""LeJEPA v8 Set Transformer model and inference loader.

The public inference API is intentionally small:

- ``encode_tokens(x, gene_idx=None)``
- ``encode_pooled(x, gene_idx=None)``
- ``load_for_inference(checkpoint, manifest)``

The Figure 2 adapter uses only that API, so downstream evaluation does not need
to reconstruct internal pretraining modules.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclass
class FoundationDXConfig:
    n_genes: int
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 4
    n_inducing: int = 128
    dropout: float = 0.1
    architecture: str = "shared_encoder"


class MAB(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        h, _ = self.attn(q, k, k, need_weights=False)
        x = self.ln1(q + self.dropout(h))
        return self.ln2(x + self.dropout(self.ff(x)))


class ISAB(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_inducing: int, dropout: float):
        super().__init__()
        self.I = nn.Parameter(torch.randn(n_inducing, d_model) / (d_model**0.5))
        self.mab1 = MAB(d_model, n_heads, dropout)
        self.mab2 = MAB(d_model, n_heads, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        inducing = self.I.unsqueeze(0).expand(b, -1, -1)
        h = self.mab1(inducing, x)
        return self.mab2(x, h)


class PMA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, n_seeds: int = 1):
        super().__init__()
        self.S = nn.Parameter(torch.randn(n_seeds, d_model) / (d_model**0.5))
        self.mab = MAB(d_model, n_heads, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        seeds = self.S.unsqueeze(0).expand(b, -1, -1)
        return self.mab(seeds, x)


class SetEncoder(nn.Module):
    def __init__(self, config: FoundationDXConfig | dict[str, Any]):
        super().__init__()
        if isinstance(config, dict):
            config = FoundationDXConfig(**config)
        self.config = config
        self.n_genes = int(config.n_genes)
        self.d_model = int(config.d_model)
        self.gene_emb = nn.Embedding(config.n_genes, config.d_model)
        self.value_proj = nn.Linear(1, config.d_model)
        self.input_ln = nn.LayerNorm(config.d_model)
        self.isabs = nn.ModuleList(
            [
                ISAB(config.d_model, config.n_heads, config.n_inducing, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.pma = PMA(config.d_model, config.n_heads, config.dropout, n_seeds=1)

    def _resolve_gene_idx(self, x: torch.Tensor, gene_idx: torch.Tensor | None) -> torch.Tensor:
        b, g = x.shape
        if gene_idx is None:
            return torch.arange(g, device=x.device).unsqueeze(0).expand(b, -1)
        gene_idx = gene_idx.to(device=x.device, dtype=torch.long)
        if gene_idx.ndim == 1:
            if gene_idx.numel() != g:
                raise ValueError(f"gene_idx has {gene_idx.numel()} genes but x has {g} columns")
            return gene_idx.unsqueeze(0).expand(b, -1)
        if gene_idx.ndim == 2:
            if gene_idx.shape != x.shape:
                raise ValueError(f"gene_idx shape {tuple(gene_idx.shape)} does not match x shape {tuple(x.shape)}")
            return gene_idx
        raise ValueError("gene_idx must be None, 1D, or 2D")

    def encode_tokens(self, x: torch.Tensor, gene_idx: torch.Tensor | None = None) -> torch.Tensor:
        gene_idx = self._resolve_gene_idx(x, gene_idx)
        h = self.gene_emb(gene_idx) + self.value_proj(x.unsqueeze(-1))
        h = self.input_ln(h)
        for block in self.isabs:
            h = block(h)
        return h

    def encode_pooled(self, x: torch.Tensor, gene_idx: torch.Tensor | None = None) -> torch.Tensor:
        h = self.encode_tokens(x, gene_idx=gene_idx)
        return self.pma(h)[:, 0, :]


class FoundationDXModel(nn.Module):
    def __init__(self, config: FoundationDXConfig | dict[str, Any]):
        super().__init__()
        if isinstance(config, dict):
            config = FoundationDXConfig(**config)
        if config.architecture not in {"shared_encoder", "global_local"}:
            raise ValueError(f"Unsupported LeJEPA v8 architecture: {config.architecture!r}")
        self.config = config
        self.n_genes = int(config.n_genes)
        self.d_model = int(config.d_model)
        self.architecture = str(config.architecture)
        self.global_encoder = SetEncoder(config)
        self.local_encoder = SetEncoder(config) if self.architecture == "global_local" else None

    def _encoder(self, encoder: str | None = None) -> SetEncoder:
        name = encoder or "global"
        if name == "global":
            return self.global_encoder
        if name == "local":
            return self.local_encoder if self.local_encoder is not None else self.global_encoder
        raise ValueError(f"Unsupported encoder selector: {encoder!r}")

    @property
    def gene_emb(self) -> nn.Embedding:
        return self.global_encoder.gene_emb

    def encode_tokens(
        self,
        x: torch.Tensor,
        gene_idx: torch.Tensor | None = None,
        encoder: str | None = None,
    ) -> torch.Tensor:
        return self._encoder(encoder).encode_tokens(x, gene_idx=gene_idx)

    def encode_pooled(
        self,
        x: torch.Tensor,
        gene_idx: torch.Tensor | None = None,
        encoder: str | None = None,
    ) -> torch.Tensor:
        return self._encoder(encoder).encode_pooled(x, gene_idx=gene_idx)

    def forward(
        self,
        x: torch.Tensor,
        gene_idx: torch.Tensor | None = None,
        mode: str = "tokens",
        encoder: str | None = None,
    ) -> torch.Tensor:
        if mode == "tokens":
            return self.encode_tokens(x, gene_idx=gene_idx, encoder=encoder)
        if mode == "pooled":
            return self.encode_pooled(x, gene_idx=gene_idx, encoder=encoder)
        raise ValueError(f"Unsupported LeJEPA v8 forward mode: {mode!r}")

    def to_config_dict(self) -> dict[str, Any]:
        return asdict(self.config)


def _read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def _state_dict_from_checkpoint(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ["model_state_dict", "state_dict"]:
            if key in payload and isinstance(payload[key], dict):
                return payload[key]
        if payload and all(hasattr(v, "shape") for v in payload.values()):
            return payload
    raise ValueError("Checkpoint does not contain a LeJEPA v8 model state dict")


def load_for_inference(checkpoint: str | Path, manifest: str | Path | dict[str, Any]) -> FoundationDXModel:
    """Load a frozen LeJEPA v8 encoder for downstream inference."""

    manifest_obj = _read_json(manifest) if not isinstance(manifest, dict) else dict(manifest)
    ckpt = torch.load(checkpoint, map_location=torch.device("cpu"), weights_only=False)
    model_config = manifest_obj.get("model_config")
    if model_config is None and isinstance(ckpt, dict):
        model_config = ckpt.get("model_config")
    if model_config is None:
        raise ValueError("LeJEPA v8 manifest/checkpoint is missing model_config")

    model = FoundationDXModel(model_config)
    model.load_state_dict(_state_dict_from_checkpoint(ckpt), strict=True)
    model.eval()
    return model
