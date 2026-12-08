"""Portable deployment-bundle serialization and prediction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import read_and_align_expression
from .heads import LowRankBilinearHead, MedianIQRTargetScaler, predict_head
from .models import ASSET_PATH_KEYS, FrozenEncoder, encoder_identity, load_encoder, load_registry, model_reporting, read_gene_order
from .preprocessing import (
    NATIVE_KIND, ExpressionPreprocessor, load_expression_scaler,
    preprocessing_kind, transform_model_input,
)
from .resources import ensembl_mapping_path, resource_root
from .tokens import extract_tokens
from .utils import read_json, resolve_device, sequence_sha256, sha256_file, write_json


def probability_label(value: Any, index: int) -> str:
    text = "".join(character if character.isalnum() else "_" for character in str(value)).strip("_")
    return text or f"class_{index}"


def model_identity(entry: dict[str, Any], asset_root: str | Path) -> dict[str, Any]:
    root = Path(asset_root).resolve()
    identity = {
        **encoder_identity(entry),
        "name": entry["name"],
        "architecture": entry["architecture"],
        "encoder_branch": entry.get("encoder_branch"),
        "expected_gene_count": int(entry["expected_gene_count"]),
        "token_dimension": int(entry["token_dimension"]),
        "checkpoint_sha256": entry["checkpoint_sha256"],
        "gene_order_sha256": entry["gene_order_sha256"],
        "provenance": entry.get("provenance", {}),
    }
    if entry.get("display_name"):
        identity["display_name"] = entry["display_name"]
    for key in ASSET_PATH_KEYS:
        if entry.get(key):
            identity[key] = str(Path(entry[key]).resolve().relative_to(root))
            if entry.get(f"{key}_sha256"):
                identity[f"{key}_sha256"] = entry[f"{key}_sha256"]
    return identity


def save_head_artifacts(directory: Path, fit: Any) -> None:
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    model = fit.model.cpu().eval()
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(state, directory / "head_state.pt")
    np.save(directory / "U.npy", model.U.detach().numpy())
    np.save(directory / "V.npy", model.V.detach().numpy())
    np.save(directory / "output_weight.npy", model.output.weight.detach().numpy())
    if model.output.bias is not None:
        np.save(directory / "output_bias.npy", model.output.bias.detach().numpy())
    write_json(
        directory / "head_metadata.json",
        {
            "task": model.task,
            "n_genes": model.n_genes,
            "token_dimension": model.token_dim,
            "rank": model.rank,
            "n_classes": model.n_classes,
            "params": fit.params,
            "history": list(fit.history),
            "target_scaler": None if fit.target_scaler is None else fit.target_scaler.to_dict(),
        },
    )


def save_deployment_bundle(
    directory: str | Path,
    *,
    entry: dict[str, Any],
    asset_root: str | Path,
    gene_order: list[str],
    scaler: ExpressionPreprocessor,
    fit: Any,
    task_metadata: dict[str, Any],
    input_contract: dict[str, Any],
    standardized_reconstruction_input: np.ndarray,
    reconstruction_prediction: np.ndarray,
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = model_identity(entry, asset_root)
    scaler.save(directory / "expression_scaler.npz")
    save_head_artifacts(directory, fit)
    (directory / "gene_order.txt").write_text("\n".join(gene_order) + "\n", encoding="utf-8")
    np.savez_compressed(
        directory / "reconstruction_test.npz",
        standardized_input=np.asarray(standardized_reconstruction_input, dtype=np.float32),
        expected_prediction=np.asarray(reconstruction_prediction),
    )
    write_json(directory / "model_identity.json", identity)
    write_json(
        directory / "metadata.json",
        {
            "schema": "foundationdx_byod_deployment_v1",
            "model_name": entry["name"],
            **model_reporting(entry),
            "model_identity": identity,
            "gene_order_sha256": sequence_sha256(gene_order),
            "task_metadata": task_metadata,
            "input_contract": input_contract,
            "head_metadata": read_json(directory / "head_metadata.json"),
            "files": {
                "gene_order": "gene_order.txt",
                "scaler": "expression_scaler.npz",
                "head_state": "head_state.pt",
                "reconstruction": "reconstruction_test.npz",
            },
        },
    )
    manifest_files = [
        "metadata.json",
        "model_identity.json",
        "gene_order.txt",
        "expression_scaler.npz",
        "head_state.pt",
        "head_metadata.json",
        "U.npy",
        "V.npy",
        "output_weight.npy",
        "reconstruction_test.npz",
    ]
    if (directory / "output_bias.npy").is_file():
        manifest_files.append("output_bias.npy")
    write_json(
        directory / "bundle_manifest.json",
        {
            "schema": "foundationdx_byod_bundle_manifest_v1",
            "files": {
                name: {
                    "size_bytes": (directory / name).stat().st_size,
                    "sha256": sha256_file(directory / name),
                }
                for name in manifest_files
            },
        },
    )


def _discover_asset_root(bundle: Path, explicit: str | Path | None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    package_assets = resource_root() / "assets"
    candidates = [package_assets]
    candidates.extend(parent / "assets" for parent in [bundle, *bundle.parents])
    for candidate in candidates:
        if (candidate / "model_registry.json").is_file():
            return candidate.resolve()
    raise FileNotFoundError("Could not locate assets/model_registry.json; pass asset_root explicitly")


def _load_tensor_state(path: Path) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


@dataclass
class Deployment:
    directory: Path
    metadata: dict[str, Any]
    encoder: FrozenEncoder
    head: LowRankBilinearHead
    scaler: ExpressionPreprocessor
    gene_order: list[str]
    target_scaler: MedianIQRTargetScaler | None
    device: str

    @property
    def task(self) -> str:
        return str(self.metadata["task_metadata"]["task_type"])


def load_deployment(
    path: str | Path,
    *,
    asset_root: str | Path | None = None,
    device: str = "auto",
    verify_reconstruction: bool = True,
) -> Deployment:
    directory = Path(path).resolve()
    bundle_manifest = read_json(directory / "bundle_manifest.json")
    if bundle_manifest.get("schema") != "foundationdx_byod_bundle_manifest_v1":
        raise ValueError("Unsupported or missing deployment integrity manifest")
    manifest_files = bundle_manifest.get("files")
    required_files = {
        "metadata.json",
        "model_identity.json",
        "gene_order.txt",
        "expression_scaler.npz",
        "head_state.pt",
        "head_metadata.json",
        "U.npy",
        "V.npy",
        "output_weight.npy",
        "reconstruction_test.npz",
    }
    if not isinstance(manifest_files, dict) or not required_files.issubset(manifest_files):
        missing = sorted(required_files.difference(manifest_files or {}))
        raise ValueError(f"Deployment integrity manifest is missing required files: {missing}")
    unexpected = set(manifest_files).difference(required_files | {"output_bias.npy"})
    if unexpected:
        raise ValueError(f"Deployment integrity manifest has unexpected files: {sorted(unexpected)}")
    for name, record in manifest_files.items():
        if (
            not isinstance(name, str)
            or not name
            or "/" in name
            or "\\" in name
            or Path(name).is_absolute()
            or Path(name).name != name
        ):
            raise ValueError(f"Unsafe deployment manifest path: {name!r}")
        if not isinstance(record, dict) or set(record) != {"size_bytes", "sha256"}:
            raise ValueError(f"Invalid deployment manifest record for {name}")
        file_path = directory / name
        if not file_path.is_file():
            raise FileNotFoundError(f"Deployment bundle is missing {name}")
        if file_path.stat().st_size != int(record["size_bytes"]) or sha256_file(file_path) != record["sha256"]:
            raise ValueError(f"Deployment bundle integrity check failed for {name}")
    metadata = read_json(directory / "metadata.json")
    if metadata.get("schema") != "foundationdx_byod_deployment_v1":
        raise ValueError(f"Unsupported deployment bundle: {directory}")
    expected_runtime_files = {
        "gene_order": "gene_order.txt",
        "scaler": "expression_scaler.npz",
        "head_state": "head_state.pt",
        "reconstruction": "reconstruction_test.npz",
    }
    if metadata.get("files") != expected_runtime_files:
        raise ValueError("Deployment metadata contains unexpected runtime file paths")
    task_name = metadata.get("head_metadata", {}).get("task")
    should_have_bias = task_name != "survival"
    if ("output_bias.npy" in manifest_files) != should_have_bias:
        raise ValueError("Deployment manifest/output-bias state is inconsistent with the task")
    resolved_device = resolve_device(device)
    assets = _discover_asset_root(directory, asset_root)
    registry = load_registry(assets / "model_registry.json", asset_root=assets)
    name = metadata["model_name"]
    if name not in registry["models"]:
        raise KeyError(f"Deployment model {name!r} is not in the selected registry")
    entry = registry["models"][name]
    expected_identity = metadata["model_identity"]
    for key in ["checkpoint_sha256", "gene_order_sha256", "expected_gene_count", "token_dimension"]:
        if entry.get(key) != expected_identity.get(key):
            raise ValueError(f"Deployment/asset identity mismatch for {key}")
    # Older bundles only recorded the checkpoint and vocabulary contract.
    # New identities bind code/configuration/statistics as well, and native
    # M1000 never accepts a legacy or incomplete preprocessing contract.
    for key, value in encoder_identity(entry).items():
        if (key in expected_identity or preprocessing_kind(entry) == NATIVE_KIND) and expected_identity.get(key) != value:
            raise ValueError(f"Deployment/asset identity mismatch for {key}")
    if preprocessing_kind(entry) == NATIVE_KIND:
        contract = metadata["input_contract"]
        if (contract.get("normalization") != NATIVE_KIND
                or contract.get("checkpoint_pretraining_statistics_applied") is not True
                or contract.get("preprocessing_sha256") != entry["preprocessing_sha256"]):
            raise ValueError("Deployment native preprocessing contract is missing or inconsistent")
    encoder = load_encoder(entry, device=resolved_device, verify_hashes=True)
    gene_order = read_gene_order(directory / metadata["files"]["gene_order"])
    if gene_order != encoder.gene_order or sequence_sha256(gene_order) != metadata["gene_order_sha256"]:
        raise ValueError("Deployment gene order does not match the frozen encoder")
    scaler = load_expression_scaler(directory / metadata["files"]["scaler"], entry)
    head_meta = metadata["head_metadata"]
    head = LowRankBilinearHead(
        int(head_meta["n_genes"]),
        int(head_meta["token_dimension"]),
        int(head_meta["rank"]),
        str(head_meta["task"]),
        n_classes=int(head_meta["n_classes"]) if head_meta["task"] == "multiclass" else None,
    )
    head.load_state_dict(_load_tensor_state(directory / metadata["files"]["head_state"]), strict=True)
    head = head.to(resolved_device).eval()
    target_scaler = (
        None
        if head_meta.get("target_scaler") is None
        else MedianIQRTargetScaler.from_dict(head_meta["target_scaler"])
    )
    deployment = Deployment(directory, metadata, encoder, head, scaler, gene_order, target_scaler, resolved_device)
    if verify_reconstruction:
        with np.load(directory / metadata["files"]["reconstruction"], allow_pickle=False) as fixture:
            standardized = fixture["standardized_input"].astype(np.float32)
            expected = fixture["expected_prediction"]
        tokens = encoder.encode_tokens(standardized)
        observed = predict_head(
            head,
            tokens,
            device=resolved_device,
            target_scaler=target_scaler,
        )
        if not np.allclose(observed, expected, rtol=2e-4, atol=2e-5):
            raise RuntimeError("Deployment reconstruction test failed")
    return deployment


def predict_with_deployment(
    deployment: Deployment,
    expression: str | Path,
    *,
    sample_id_column: str | None = None,
    gene_id_type: str | None = None,
    scale: str | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    contract = deployment.metadata["input_contract"]
    sample_id_column = sample_id_column or contract["sample_id_column"]
    gene_id_type = gene_id_type or contract["gene_id_type"]
    requested_scale = scale or contract["scale"]
    if requested_scale != contract["scale"]:
        raise ValueError(
            f"Deployment requires input.scale={contract['scale']!r}, received {requested_scale!r}"
        )
    asset_root = Path(deployment.encoder.entry["_asset_root"]).resolve()
    aligned = read_and_align_expression(
        expression,
        sample_id_column,
        gene_id_type,
        deployment.gene_order,
        ensembl_mapping_path(asset_root),
        warn_overlap_fraction=float(contract["warn_overlap_fraction"]),
        min_overlap_fraction=float(contract["min_overlap_fraction"]),
        min_overlap_genes=int(contract["min_overlap_genes"]),
        allow_low_overlap=bool(contract["allow_low_overlap"]),
        cohort="prediction",
        verify_paper_mapping=True,
    )
    transformed = transform_model_input(aligned.values, requested_scale, deployment.encoder.entry)
    standardized = deployment.scaler.transform(transformed, aligned.present_mask)
    tokens = extract_tokens(
        deployment.encoder,
        standardized,
        aligned.sample_ids,
        deployment.directory,
        model_name=deployment.encoder.entry["name"],
        model_sha256=deployment.encoder.entry["checkpoint_sha256"],
        encoder_identity=encoder_identity(deployment.encoder.entry),
        mode="streaming",
        dtype="float32",
        batch_size=int(contract.get("token_batch_size", 2)),
        cache_name="prediction",
    ).values
    predicted = predict_head(
        deployment.head,
        tokens,
        device=deployment.device,
        target_scaler=deployment.target_scaler,
    )
    frame = pd.DataFrame({"sample_id": aligned.sample_ids})
    if deployment.task == "binary":
        frame["probability"] = predicted.reshape(-1)
        frame["prediction"] = (frame["probability"] >= 0.5).astype(int)
    elif deployment.task == "multiclass":
        classes = deployment.metadata["task_metadata"]["class_order"]
        for index, label in enumerate(classes):
            frame[f"probability_{index}_{probability_label(label, index)}"] = predicted[:, index]
        indices = np.argmax(predicted, axis=1)
        frame["prediction"] = [classes[int(index)] for index in indices]
    elif deployment.task == "regression":
        frame["prediction"] = predicted.reshape(-1)
    else:
        frame["risk"] = predicted.reshape(-1)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
    return frame
