"""Stable public API shared by the CLI and notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_config
from .deployment import Deployment, load_deployment as _load_deployment, predict_with_deployment
from .pipeline import preflight, run


def load_deployment(
    path: str | Path,
    *,
    asset_root: str | Path | None = None,
    device: str = "auto",
    verify_reconstruction: bool = True,
) -> Deployment:
    return _load_deployment(
        path,
        asset_root=asset_root,
        device=device,
        verify_reconstruction=verify_reconstruction,
    )


def predict(
    deployment: Deployment | str | Path,
    expression: str | Path,
    *,
    asset_root: str | Path | None = None,
    device: str = "auto",
    sample_id_column: str | None = None,
    gene_id_type: str | None = None,
    scale: str | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Score an unlabeled expression table with a frozen deployment bundle."""

    loaded = (
        deployment
        if isinstance(deployment, Deployment)
        else load_deployment(deployment, asset_root=asset_root, device=device)
    )
    return predict_with_deployment(
        loaded,
        expression,
        sample_id_column=sample_id_column,
        gene_id_type=gene_id_type,
        scale=scale,
        output_path=output_path,
    )


__all__ = ["load_config", "preflight", "run", "load_deployment", "predict", "Deployment"]
