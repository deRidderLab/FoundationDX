"""Strict configuration loading for the standalone BYOD package."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .resources import ensembl_mapping_path, resource_root


PACKAGE_ROOT = resource_root()
SCHEMA_PATH = PACKAGE_ROOT / "schemas" / "config.schema.json"


def _validation_error_message(error: Any) -> str:
    location = ".".join(str(part) for part in error.absolute_path) or "<root>"
    return f"Invalid BYOD configuration at {location}: {error.message}"


def _validate_schema(config: dict[str, Any]) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(config), key=lambda item: list(item.absolute_path))
    if errors:
        raise ValueError(_validation_error_message(errors[0]))


def _validate_task(task: dict[str, Any]) -> None:
    task_type = task["type"]
    columns = task["columns"]
    mappings = task.get("mappings")
    class_order = task.get("class_order")
    expected_columns = {
        "binary": {"label"},
        "multiclass": {"label"},
        "regression": {"target"},
        "survival": {"event", "time"},
    }[task_type]
    if set(columns) != expected_columns:
        raise ValueError(
            f"task.type={task_type!r} requires task.columns keys {sorted(expected_columns)}, "
            f"found {sorted(columns)}"
        )
    if task_type == "binary":
        if not isinstance(mappings, dict) or set(mappings) != {"negative", "positive"}:
            raise ValueError("Binary tasks require task.mappings with exactly negative and positive")
        if type(mappings["negative"]) is type(mappings["positive"]) and mappings["negative"] == mappings["positive"]:
            raise ValueError("Binary negative and positive values must differ")
        if class_order is not None:
            raise ValueError("task.class_order is incompatible with a binary task")
    elif mappings is not None:
        raise ValueError(f"task.mappings is only valid for binary tasks, not {task_type}")
    if task_type == "multiclass":
        if class_order is not None:
            if len(class_order) < 2 or len({_typed_scalar_key(value) for value in class_order}) != len(class_order):
                raise ValueError("task.class_order must contain at least two unique values")
    elif class_order is not None:
        raise ValueError(f"task.class_order is only valid for multiclass tasks, not {task_type}")


def _typed_scalar_key(value: Any) -> tuple[str, Any]:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("number", float(value))
    return ("string", str(value))


def _validate_compatibility(raw: dict[str, Any]) -> None:
    _validate_task(raw["task"])
    evaluation = raw["evaluation"]
    mode = evaluation["mode"]
    input_config = raw["input"]
    external = raw.get("external")
    deployment = raw.get("deployment")

    if mode in {"nested_cv", "external_validation"} and not input_config.get("outcomes"):
        raise ValueError(f"evaluation.mode={mode!r} requires input.outcomes")
    if mode == "external_validation":
        if not external or not external.get("expression") or not external.get("outcomes"):
            raise ValueError("external_validation requires external.expression and external.outcomes")
    elif external is not None:
        raise ValueError(f"external is only valid for external_validation, not {mode}")

    if mode == "predict_only":
        if input_config.get("outcomes") is not None:
            raise ValueError("predict_only input must not include outcomes")
        if not deployment or not deployment.get("bundle"):
            raise ValueError("predict_only requires deployment.bundle")
        for key in ("outer_folds", "inner_folds", "group_column"):
            if key in evaluation:
                raise ValueError(f"evaluation.{key} is incompatible with predict_only")
    elif deployment is not None:
        raise ValueError(f"deployment is only valid for predict_only, not {mode}")

    group_column = evaluation.get("group_column")
    if group_column is not None and not input_config.get("outcomes"):
        raise ValueError("evaluation.group_column requires input.outcomes")

    optimization = raw.get("optimization", {})
    preset = optimization.get("preset", "default")
    candidates = optimization.get("custom_candidates")
    if preset == "custom":
        if not candidates:
            raise ValueError("optimization.preset='custom' requires custom_candidates")
    elif candidates is not None:
        raise ValueError("optimization.custom_candidates is only valid when preset='custom'")


def _resolve_user_path(value: str | None, config_directory: Path) -> str | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_directory / path
    return str(path.resolve())


def _with_input_defaults(value: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    inherited = base or {}
    return {
        **value,
        "sample_id_column": value.get("sample_id_column", inherited.get("sample_id_column", "sample_id")),
        "gene_id_type": value.get("gene_id_type", inherited.get("gene_id_type", "auto")),
        "scale": value.get("scale", inherited.get("scale")),
        "warn_overlap_fraction": float(
            value.get("warn_overlap_fraction", inherited.get("warn_overlap_fraction", 0.8))
        ),
        "min_overlap_fraction": float(
            value.get("min_overlap_fraction", inherited.get("min_overlap_fraction", 0.2))
        ),
        "min_overlap_genes": int(value.get("min_overlap_genes", inherited.get("min_overlap_genes", 1000))),
        "allow_low_overlap": bool(
            value.get("allow_low_overlap", inherited.get("allow_low_overlap", False))
        ),
    }


def load_config(path: str | Path) -> dict[str, Any]:
    """Load, strictly validate, default, and path-resolve one JSON config.

    Every user-specified relative path is anchored to the configuration file,
    never to the process current working directory. Package defaults remain
    anchored to the package itself.
    """

    config_path = Path(path).expanduser().resolve()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {config_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("BYOD configuration must be a JSON object")
    _validate_schema(raw)
    _validate_compatibility(raw)

    config = copy.deepcopy(raw)
    config_directory = config_path.parent
    config["seed"] = int(config.get("seed", 0))

    model = config["model"]
    asset_root = _resolve_user_path(model.get("asset_root"), config_directory)
    if asset_root is None:
        asset_root = str((PACKAGE_ROOT / "assets").resolve())
    registry_path = _resolve_user_path(model.get("registry_path"), config_directory)
    if registry_path is None:
        registry_path = str((Path(asset_root) / "model_registry.json").resolve())
    model["asset_root"] = asset_root
    model["registry_path"] = registry_path

    input_config = _with_input_defaults(config["input"])
    if input_config["scale"] is None:
        raise ValueError("input.scale is required")
    for key in ("expression", "outcomes"):
        input_config[key] = _resolve_user_path(input_config.get(key), config_directory)
    config["input"] = input_config

    if config.get("external") is not None:
        external = _with_input_defaults(config["external"], input_config)
        for key in ("expression", "outcomes"):
            external[key] = _resolve_user_path(external.get(key), config_directory)
        config["external"] = external

    evaluation = config["evaluation"]
    if evaluation["mode"] != "predict_only":
        evaluation.setdefault("outer_folds", 5)
        evaluation.setdefault("inner_folds", 3)
        evaluation.setdefault("group_column", None)

    optimization = config.setdefault("optimization", {})
    optimization.setdefault("preset", "default")
    optimization.setdefault("batch_size", 32)
    optimization.setdefault("device", "auto")

    tokens = config.setdefault("tokens", {})
    tokens.setdefault("mode", "temporary")
    tokens.setdefault("dtype", "float16")
    tokens.setdefault("batch_size", 2)

    output = config.setdefault("output", {})
    output.setdefault("directory", "outputs")
    output.setdefault("overwrite", False)
    output["directory"] = _resolve_user_path(output["directory"], config_directory)

    if config.get("deployment") is not None:
        config["deployment"]["bundle"] = _resolve_user_path(
            config["deployment"]["bundle"], config_directory
        )

    config["_config_path"] = str(config_path)
    config["_config_directory"] = str(config_directory)
    config["_package_root"] = str(PACKAGE_ROOT)
    config["_schema_path"] = str(SCHEMA_PATH.resolve())
    config["_mapping_path"] = str(ensembl_mapping_path(Path(asset_root)))
    return config


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe copy without private runtime metadata."""

    def convert(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items() if not str(key).startswith("_")}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "item") and callable(value.item):
            try:
                return value.item()
            except ValueError:
                pass
        return value

    result = convert(config)
    json.dumps(result, allow_nan=False)
    return result
