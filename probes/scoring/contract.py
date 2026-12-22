"""Resolve frozen scoring inputs and build a run plan without loading models."""

import csv
import hashlib
import json
import re
from pathlib import Path

from replay import PaperSource, sha256


HOME = Path(__file__).resolve().parents[2]
WORKSPACE = HOME
CANONICAL = HOME / "Pretraining/M1000_128D_best_validation_step_558000"
SCHEMA = "m1000-probe-scoring-1"
REGISTRIES = {
    "trajectory": "probes/m1000_trajectory/checkpoints/registry.csv",
    "comparisons": "pretraining_comparisons/checkpoints/registry.csv",
}
PATHWAYS = "fdx_axis_study/prepared"
EXT = "fdx_axis_study/extended_probes"
MATCHING = f"{EXT}/pan_cancer_probe4"
RECOVERY = f"{EXT}/pan_cancer_probe3"
RETRIEVAL = f"{EXT}/prepared"
PROBES = ("pathway_neighbors", "patient_matching", "pathway_recovery", "patient_retrieval")
PAPER_PROBES = PROBES[:2]
PAPER_NUMBERS = {name: i for i, name in enumerate(PAPER_PROBES, start=1)}
BASE_CODE = (
    "fdx_axis_study/__init__.py", "fdx_axis_study/common.py", "fdx_axis_study/config.json",
    "fdx_axis_study/models.py", f"{EXT}/__init__.py", f"{EXT}/common.py", f"{EXT}/models.py",
)
COMPARISON_CODE = (
    "fdx_attention_study/__init__.py", "fdx_attention_study/common.py",
    "fdx_attention_study/config.json", "fdx_attention_study/backbones.py",
    "fdx_attention_study/model.py", "fdx_attention_study/engine.py",
    "fdx_attention_study/pooling/__init__.py", "fdx_attention_study/pooling/model.py",
    "fdx_pretraining_study/__init__.py", "fdx_pretraining_study/common.py",
    "fdx_pretraining_study/config.json", "fdx_pretraining_study/model.py",
    "fdx_pretraining_study/engine.py", "fdx_pretraining_study/masks.py",
    "fdx_probes/__init__.py", "fdx_probes/common.py",
    "fdx_1000epoch_lr1e-4/vendor/model.py", "fdx_1000epoch_lr1e-4/vendor/train_core.py",
)
PROBE_CODE = {
    "pathway_neighbors": ("fdx_axis_study/math.py", "fdx_axis_study/statistics.py"),
    "patient_matching": (f"{EXT}/pan_cancer_probe4.py",),
    "pathway_recovery": (f"{EXT}/pan_cancer_probe3.py", f"{EXT}/colleague.py"),
    "patient_retrieval": (f"{EXT}/retrieval.py",),
}


def workspace_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(WORKSPACE):
        raise ValueError(f"Path must be inside the workspace: {path}")
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def identity(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def checked(path, expected):
    path = workspace_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required scoring input is missing: {path}")
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 differs for {path}; expected {expected}")
    return path


def input_record(path, checksum=None):
    path = workspace_path(path)
    if checksum is not None:
        checked(path, checksum)
    return {"path": str(path.relative_to(WORKSPACE)), "sha256": checksum or sha256(path)}


def source_record(source, logical, receipt_hash=None):
    expected = source.files[logical]["sha256"]
    if receipt_hash is not None and receipt_hash != expected:
        raise ValueError(f"The export and preparation receipt disagree for {logical}")
    return input_record(source.resolve(logical), expected)


def input_path(record):
    return checked(WORKSPACE / record["path"], record["sha256"])


def selected_checkpoints(study, arms, steps, source):
    registry_path = HOME / REGISTRIES[study]
    registry = input_record(registry_path)
    with registry_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(row["arm"], int(row["step"])) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate arm and step in {registry_path}")
    for selected, available in ((arms, {arm for arm, _ in keys}), (steps, {step for _, step in keys})):
        missing = set(selected) - available
        if missing:
            raise ValueError(f"Unknown checkpoint selections in {registry_path}: {sorted(missing)}")
    checkpoints = []
    extra = {}
    if study == "comparisons":
        extra["native_registry"] = source_record(source, f"{EXT}/registry.json")
        native = read_json(input_path(extra["native_registry"]))["available"]
        native_by_key = {(row["arm"], row["step"]): row for row in native}
        if len(native_by_key) != len(native):
            raise ValueError("Duplicate arm and step in the native model registry")
    for row in rows:
        arm, step = row["arm"], int(row["step"])
        if (arms and arm not in arms) or (steps and step not in steps):
            continue
        if row["weights"] != "installed":
            if steps:
                raise FileNotFoundError(f"Checkpoint weights absent from the export: {study}/{arm}/{step}")
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", arm) or step < 0:
            raise ValueError(f"Unsafe checkpoint key {arm}/{step}")
        checksum = row["checkpoint_sha256"]
        path = workspace_path(HOME / row["checkpoint_path"])
        if not path.is_file():
            raise FileNotFoundError(f"Installed checkpoint is missing: {path}")
        receipt = input_record(HOME / row["checkpoint_receipt_path"])
        saved_receipt = read_json(input_path(receipt))
        receipt_hash = saved_receipt.get("sha256") or saved_receipt.get("files", {}).get("checkpoint.pt")
        if receipt_hash != checksum or saved_receipt.get("step") != step:
            raise ValueError(f"Checkpoint receipt differs for {arm}/{step}")
        details = dict(arm=arm, step=step, checkpoint={"path": str(path.relative_to(WORKSPACE)), "sha256": checksum},
                       checkpoint_receipt=receipt)
        if study == "comparisons":
            record = native_by_key.get((arm, step))
            if record is None or record["checkpoint_sha256"] != checksum or record["seed"] != int(row["seed"]):
                raise ValueError(f"Native registry differs for {arm}/{step}")
            details["native"] = {key: record[key] for key in ("arm", "step", "seed", "model_config", "arm_config")}
        checkpoints.append(details)
    if not checkpoints:
        raise ValueError(f"No installed checkpoints match the selection in {registry_path}")
    return registry, sorted(checkpoints, key=lambda row: (row["arm"], row["step"])), extra


def collect_inputs(source, probes, data_root):
    assets = {}
    missing = []

    def install(logical, checksum=None):
        if logical in assets:
            if checksum is not None and assets[logical]["sha256"] != checksum:
                raise ValueError(f"Conflicting preparation receipts for {logical}")
        elif logical in source.files:
            assets[logical] = source_record(source, logical, checksum)
        else:
            if checksum is None:
                raise ValueError(f"No prepared hash for {logical}")
            path = data_root / logical
            if logical in {f"{MATCHING}/model_input.npy", f"{RECOVERY}/model_input.npy"} and not path.is_file():
                # The two original preparations pinned the same ordered pan-cancer matrix.
                other = RECOVERY if logical.startswith(f"{MATCHING}/") else MATCHING
                alternate = data_root / other / "model_input.npy"
                if alternate.is_file():
                    path = alternate
            if not path.is_file():
                missing.append(f"{path} (expected SHA-256 {checksum})")
            else:
                assets[logical] = input_record(path, checksum)

    def prepared(folder, receipt_name, names):
        receipt = f"{folder}/{receipt_name}"
        install(receipt)
        record = read_json(input_path(assets[receipt]))
        for name in names:
            checksum = record["protocol_sha256"] if name == "protocol.json" else record["files"][name]
            install(f"{folder}/{name}", checksum)

    if set(PAPER_PROBES).intersection(probes):
        names = ["model_input.npy", "patients.json"]
        if "patient_matching" in probes:
            names.append("protocol.json")
        prepared(MATCHING, "prepared.json", names)
    if "pathway_neighbors" in probes:
        for name in ("gene_names.txt", "pathways.npz", "bootstrap.npz", "pan_cancer_patients.json"):
            install(f"{PATHWAYS}/{name}")
    if "pathway_recovery" in probes:
        prepared(RECOVERY, "prepared.json", ["model_input.npy", "patients.json", "pathways.json", "splits.json",
                                               "targets.npz", "protocol.json"])
    if "patient_retrieval" in probes:
        prepared(RETRIEVAL, "done.json", ["model_input.npy", "patients.json", "bootstrap.npz", "retrieval_views.json"])
    if missing:
        raise FileNotFoundError("Missing frozen scoring inputs:\n  " + "\n  ".join(missing))
    return assets


def own_code(study):
    files = [HOME / "probes/score.py", *sorted(Path(__file__).parent.glob("*.py")),
             HOME / "probes/shared/replay.py", HOME / "probes/shared/archived_files.py"]
    if study == "trajectory":
        files.extend(sorted((CANONICAL / "m1000").glob("*.py")))
    return [input_record(path) for path in files]


def build_plan(study, arms, steps, probes, input_root):
    probes = tuple(probe for probe in PROBES if probe in (probes or PAPER_PROBES))
    if study == "trajectory" and "patient_retrieval" in probes:
        raise ValueError("Patient retrieval uses the frozen 64D comparison models. Select --study comparisons.")
    source = PaperSource()
    registry, checkpoints, extra = selected_checkpoints(study, arms, steps, source)
    data = collect_inputs(source, probes, workspace_path(input_root))
    logical_code = {*BASE_CODE, *(key for probe in probes for key in PROBE_CODE[probe])}
    if study == "comparisons":
        logical_code.update(COMPARISON_CODE)
    code = {key: source_record(source, key) for key in sorted(logical_code)}
    if study == "trajectory":
        canonical = input_record(CANONICAL / "config.json")
        extra["canonical_config"] = canonical
        genes = data.get(f"{PATHWAYS}/gene_names.txt")
        if genes is not None and genes["sha256"] != read_json(input_path(canonical))["gene_names_sha256"]:
            raise ValueError("The retained pathway annotations use a different canonical gene order")
    return dict(schema=SCHEMA, study=study, probes=list(probes), registry=registry, checkpoints=checkpoints,
                sources=extra, data=data, historical_code=code, local_code=own_code(study))
