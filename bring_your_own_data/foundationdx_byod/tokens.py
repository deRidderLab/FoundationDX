"""Frozen-encoder token extraction and identity-checked cache handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .utils import array_sha256, sequence_sha256, stable_sha256, write_json


@dataclass
class TokenArray:
    values: np.ndarray
    path: Path | None
    identity: dict[str, Any]


def token_disk_bytes(n_samples: int, n_genes: int, token_dim: int, dtype: str = "float16") -> int:
    return int(n_samples) * int(n_genes) * int(token_dim) * np.dtype(dtype).itemsize


def token_identity(
    *,
    model_name: str,
    model_sha256: str,
    sample_ids: list[str],
    standardized_expression: np.ndarray,
    dtype: str,
    encoder_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "schema": "foundationdx_byod_token_cache_v2",
        "model_name": model_name,
        "model_sha256": model_sha256,
        "encoder_identity": encoder_identity,
        "sample_ids_sha256": sequence_sha256(sample_ids),
        "expression_sha256": array_sha256(np.asarray(standardized_expression, dtype=np.float32)),
        "dtype": dtype,
        "shape": [int(len(sample_ids)), int(standardized_expression.shape[1])],
    }
    return {**payload, "identity_sha256": stable_sha256(payload)}


def extract_tokens(
    encoder: Any,
    expression: np.ndarray,
    sample_ids: list[str],
    cache_dir: str | Path,
    *,
    model_name: str,
    model_sha256: str,
    mode: str,
    dtype: str,
    batch_size: int,
    cache_name: str,
    encoder_identity: dict[str, Any] | None = None,
) -> TokenArray:
    """Extract tokens to an NPY memmap or an in-memory array.

    ``temporary`` and ``keep`` both use an identity-bearing NPY memmap. The
    caller owns lifecycle policy. ``streaming`` avoids a disk cache and holds
    the extracted batches in memory, which is useful on systems with fast RAM
    but limited scratch space.
    """

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    identity = token_identity(
        model_name=model_name,
        model_sha256=model_sha256,
        sample_ids=sample_ids,
        standardized_expression=expression,
        dtype=dtype,
        encoder_identity=encoder_identity,
    )
    output_dtype = np.dtype(dtype)
    n_samples, n_genes = map(int, expression.shape)
    token_dim = int(encoder.token_dim)
    shape = (n_samples, n_genes, token_dim)

    if mode == "streaming":
        chunks: list[np.ndarray] = []
        for start in range(0, n_samples, int(batch_size)):
            stop = min(n_samples, start + int(batch_size))
            chunk = encoder.encode_tokens(expression[start:stop])
            chunk = np.asarray(chunk, dtype=output_dtype)
            if chunk.shape != (stop - start, n_genes, token_dim):
                raise RuntimeError(f"Encoder returned {chunk.shape}; expected {(stop - start, n_genes, token_dim)}")
            if not np.isfinite(chunk).all():
                raise RuntimeError("Frozen encoder returned non-finite token values")
            chunks.append(chunk)
        values = np.concatenate(chunks, axis=0) if chunks else np.empty(shape, dtype=output_dtype)
        return TokenArray(values=values, path=None, identity=identity)

    path = cache_dir / f"{cache_name}.{identity['identity_sha256'][:16]}.npy"
    meta_path = path.with_suffix(".identity.json")
    if path.exists() and meta_path.exists():
        try:
            from .utils import read_json

            stored = read_json(meta_path)
            cached = np.load(path, mmap_mode="r")
            if stored == identity and tuple(cached.shape) == shape and cached.dtype == output_dtype:
                return TokenArray(values=cached, path=path, identity=identity)
        except (OSError, ValueError):
            pass

    output = np.lib.format.open_memmap(path, mode="w+", dtype=output_dtype, shape=shape)
    for start in range(0, n_samples, int(batch_size)):
        stop = min(n_samples, start + int(batch_size))
        chunk = np.asarray(encoder.encode_tokens(expression[start:stop]), dtype=output_dtype)
        if chunk.shape != (stop - start, n_genes, token_dim):
            raise RuntimeError(f"Encoder returned {chunk.shape}; expected {(stop - start, n_genes, token_dim)}")
        if not np.isfinite(chunk).all():
            raise RuntimeError("Frozen encoder returned non-finite token values")
        output[start:stop] = chunk
    output.flush()
    del output
    write_json(meta_path, identity)
    return TokenArray(values=np.load(path, mmap_mode="r"), path=path, identity=identity)
