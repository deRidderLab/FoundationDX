"""Locate the BYOD resources bundled in a wheel or source checkout."""

import os
from pathlib import Path


def resource_root() -> Path:
    package = Path(__file__).resolve().parent
    installed = package / "_resources"
    return installed if installed.is_dir() else package.parent


def ensembl_mapping_path(asset_root: Path) -> Path:
    configured = os.environ.get("FOUNDATIONDX_ENSEMBL_MAPPING")
    if configured:
        return Path(configured).expanduser().resolve()
    return asset_root / "mappings" / "ensembl_to_symbol.csv"
