"""Portable frozen-encoder registry and checkpoint loaders."""

from __future__ import annotations

import csv
import importlib
import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .utils import read_json, sha256_file, stable_sha256


MODEL_KEY = "m1000_128d_best_validation_step558000"
STEP = 558000
CHECKPOINT_SHA256 = "70fe0a12c3411c62a5fdd02b771684cb85ab78bb45ff41e42200f4ae3c77674a"

ASSET_PATH_KEYS = (
    "checkpoint", "gene_order", "model_py", "model_config",
    "preprocessing", "export_manifest", "reference", "selection_metadata", "validation_history",
)


def _asset_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Asset paths must be relative to the asset root: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Asset path escapes the asset root: {relative}")
    return resolved


def encoder_identity(entry: dict[str, Any]) -> dict[str, Any]:
    """Portable identity for every asset that controls encoder inference."""
    identity = {
        key: entry[key] for key in (
            "name", "architecture", "encoder_branch", "expected_gene_count",
            "token_dimension", "architecture_details", "preprocessing_kind",
        ) if key in entry
    }
    for key in ASSET_PATH_KEYS:
        if entry.get(f"{key}_sha256"):
            identity[f"{key}_sha256"] = entry[f"{key}_sha256"]
    if entry.get("source_files"):
        identity["source_files"] = entry["source_files"]
    return identity


def model_reporting(entry: dict[str, Any]) -> dict[str, Any]:
    """Human-readable model choice and its recorded selection provenance."""
    report = {"model_label": entry.get("display_name", entry["name"])}
    selection = entry.get("provenance", {}).get("selection")
    if selection is not None:
        report["model_selection"] = selection
    return report


def _torch_load_weights(path: Path) -> Any:
    import torch

    try:
        return torch.load(path, map_location=torch.device("cpu"), weights_only=True)
    except TypeError:  # PyTorch < 2.0
        return torch.load(path, map_location=torch.device("cpu"))


def read_gene_order(path: str | Path) -> list[str]:
    genes = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not genes or len(set(genes)) != len(genes):
        raise ValueError(f"Gene order must be non-empty and unique: {path}")
    return genes


def load_registry(registry_path: str | Path, asset_root: str | Path | None = None) -> dict[str, Any]:
    registry_path = Path(registry_path).resolve()
    registry = read_json(registry_path)
    if registry.get("schema_version") != 1 or not isinstance(registry.get("models"), dict):
        raise ValueError(f"Unsupported model registry schema: {registry_path}")
    if registry.get("default_model") != MODEL_KEY or set(registry["models"]) != {MODEL_KEY}:
        raise ValueError(f"The paper release supports only {MODEL_KEY}")
    root = Path(asset_root).resolve() if asset_root is not None else registry_path.parent.resolve()
    resolved: dict[str, Any] = {**registry, "registry_path": str(registry_path), "asset_root": str(root), "models": {}}
    for name, raw in registry["models"].items():
        entry = dict(raw)
        for key in ASSET_PATH_KEYS:
            if entry.get(key):
                entry[key] = str(_asset_path(root, entry[key]))
        entry["name"] = name
        entry["_asset_root"] = str(root)
        resolved["models"][name] = entry
    return resolved


def _validate_m1000_selection(entry: dict[str, Any]) -> None:
    """Bind the best-loss claim to the export and its aggregate validation history."""
    selection = read_json(entry["selection_metadata"])
    manifest = read_json(entry["export_manifest"])
    root = Path(entry["export_manifest"]).parent
    for key in ("checkpoint", "selection_metadata", "validation_history"):
        relative = Path(entry[key]).relative_to(root).as_posix()
        if manifest["files"].get(relative) != entry[f"{key}_sha256"]:
            raise ValueError(f"M1000 selection export identity mismatch: {key}")
    if (manifest.get("step") != STEP
            or manifest.get("model_id") != "M1000_128d"
            or selection != manifest.get("selection")
            or selection != entry.get("provenance", {}).get("selection")
            or selection.get("step") != STEP
            or selection.get("direction") != "min"
            or selection.get("metric") != "full-validation combined loss"
            or selection.get("history_sha256") != entry["validation_history_sha256"]
            or selection.get("checkpoint_sha256") != manifest.get("source_checkpoint_sha256")
            or selection.get("checkpoint_sha256") != entry["provenance"]["source_checkpoint_sha256"]
            or selection.get("history") != Path(entry["validation_history"]).relative_to(root).as_posix()):
        raise ValueError("M1000 best-validation selection metadata is inconsistent with the selected export")
    with Path(entry["validation_history"]).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    try:
        history = [(int(row["step"]), float(row["validation_loss"]), int(row["validation_samples"]),
                    float(row["epoch"])) for row in rows]
        cutoff = int(selection["selected_through_step"])
        samples = int(selection["validation_samples"])
        if (not history or samples <= 0 or max(row[0] for row in history) != cutoff
                or len({row[0] for row in history}) != len(history)
                or any(step < 0 or not math.isfinite(loss) or n != samples or not math.isfinite(epoch)
                       for step, loss, n, epoch in history)):
            raise ValueError("Invalid validation history")
        best = min(history, key=lambda row: (row[1], row[0]))
        if (best[0] != selection["step"] or best[1] != selection["validation_loss"]
                or best[3] != selection["epoch"]):
            raise ValueError("Selected checkpoint does not minimize recorded validation loss")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"M1000 best-validation history is inconsistent: {error}") from error


def validate_model_assets(entry: dict[str, Any], verify_hashes: bool = True) -> dict[str, Any]:
    records: dict[str, Any] = {}
    if (entry.get("name") != MODEL_KEY or entry.get("architecture") != "m1000_axis_ssl"
            or entry.get("checkpoint_step") != STEP or entry.get("checkpoint_sha256") != CHECKPOINT_SHA256):
        raise ValueError("The paper release requires the epoch-775 M1000 checkpoint")
    if any(not entry.get(key) or not entry.get(f"{key}_sha256") for key in ASSET_PATH_KEYS):
        raise ValueError("Incomplete inference asset registry")
    if entry.get("preprocessing_kind") != "m1000_native_frozen":
        raise ValueError("M1000 requires native frozen preprocessing")
    package = Path(entry["model_py"]).parent
    sources = entry.get("source_files", [])
    paths = [_asset_path(Path(entry["_asset_root"]), item["path"]) for item in sources]
    required_sources = {package / name for name in ("__init__.py", "model.py", "backbone.py", "native.py", "objectives.py")}
    if set(paths) != required_sources or len(paths) != len(required_sources):
        raise ValueError("M1000 source inventory must bind the complete native package")
    for key in ASSET_PATH_KEYS:
        if not entry.get(key):
            continue
        path = Path(entry[key])
        if not path.is_file():
            raise FileNotFoundError(f"{entry['name']}: missing {key}: {path}. Restore the bundled file from this release and run install_assets.py to verify its checksum.")
        observed = sha256_file(path)
        expected = entry.get(f"{key}_sha256")
        if verify_hashes and expected and observed != expected:
            raise ValueError(f"{entry['name']}: {key} SHA256 mismatch: expected {expected}, observed {observed}")
        records[key] = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": observed}
    if entry.get("source_files"):
        source_records = []
        for item in entry["source_files"]:
            path = _asset_path(Path(entry["_asset_root"]), item["path"])
            observed = sha256_file(path)
            if verify_hashes and (observed != item["sha256"] or path.stat().st_size != item["size_bytes"]):
                raise ValueError(f"{entry['name']}: source SHA256/size mismatch: {item['path']}")
            source_records.append({"path": item["path"], "sha256": observed, "size_bytes": path.stat().st_size})
        records["source_files"] = source_records
    _validate_m1000_selection(entry)
    genes = read_gene_order(entry["gene_order"])
    expected_genes = int(entry["expected_gene_count"])
    if len(genes) != expected_genes:
        raise ValueError(f"{entry['name']}: gene order has {len(genes)} genes, expected {expected_genes}")
    records["expected_gene_count"] = expected_genes
    records["token_dimension"] = int(entry["token_dimension"])
    return records


def load_m1000(entry: dict[str, Any]):
    """Load the native package in a namespace bound to its location and bytes."""
    import torch

    package = Path(entry["model_py"]).parent
    namespace = "foundationdx_byod_m1000_" + stable_sha256({
        "package": str(package.resolve()), "sources": entry["source_files"],
    })[:24]
    if namespace not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            namespace, package / "__init__.py", submodule_search_locations=[str(package)]
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import bundled M1000 package: {package}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[namespace] = module
        spec.loader.exec_module(module)
    native = importlib.import_module(f"{namespace}.model")
    saved = _torch_load_weights(Path(entry["checkpoint"]))
    config = read_json(entry["model_config"])
    if (saved["model_id"], saved["step"], saved["seed"]) != ("M1000_128d", STEP, 0):
        raise ValueError("Wrong M1000 checkpoint identity")
    for checkpoint_key, config_key in (("model_config", "model_config"), ("arm_config", "arm_config"), ("loss_config", "loss")):
        if saved[checkpoint_key] != config[config_key]:
            raise ValueError(f"M1000 checkpoint/configuration mismatch: {config_key}")
    if (config["model_config"]["n_genes"] != int(entry["expected_gene_count"])
            or config["model_config"]["d_model"] != int(entry["token_dimension"])
            or config["arm_config"]["slots"] != 1
            or config["gene_names_sha256"] != entry["gene_order_sha256"]):
        raise ValueError("M1000 configuration/registry dimensions or gene order differ")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = native.AxisSSL(saved["model_config"], saved["arm_config"], saved["loss_config"], False)
    model.load_state_dict(saved["training_state_dict"], strict=True)
    return model.float().eval()


@dataclass
class FrozenEncoder:
    model: Any
    entry: dict[str, Any]
    gene_order: list[str]
    device: str

    @property
    def token_dim(self) -> int:
        return int(self.entry["token_dimension"])

    def encode_tokens(self, expression: np.ndarray, gene_indices: np.ndarray | list[int] | None = None) -> np.ndarray:
        import torch

        tensor = torch.as_tensor(expression, dtype=torch.float32, device=self.device)
        index_tensor = None if gene_indices is None else torch.as_tensor(gene_indices, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            with torch.autocast(device_type=tensor.device.type, enabled=False):
                result = self.model.backbone.encode_tokens(tensor, gene_idx=index_tensor)
        return result.detach().cpu().numpy()


def load_encoder(entry: dict[str, Any], device: str = "cpu", verify_hashes: bool = True) -> FrozenEncoder:
    validate_model_assets(entry, verify_hashes=verify_hashes)
    model = load_m1000(entry)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return FrozenEncoder(model=model, entry=entry, gene_order=read_gene_order(entry["gene_order"]), device=device)
