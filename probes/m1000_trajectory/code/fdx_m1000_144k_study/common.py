from __future__ import annotations

import csv
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OLD = REPO / "fdx_m1000_72k_study"
PORTABLE = REPO / "exports/m1000_training_2026-10-20"
DATA = REPO / "fdx_pretraining_study/prepared"
PARENT = OLD / "runs/M1000_128d/checkpoints/step_072000.pt"
PARENT_SHA256 = "ce12fd1806115ce4cac3ecdb8789ade138bdb33568963403cda22278debec82c"
PARENT_SIGNATURE = "071d9b5c6b9d28ad0ae3bf66d1d58f677aeec9783ee0e9d303fe3eb3a2191cb4"
RUN = ROOT / "runs/M1000_128d"
REPORT = REPO / "reports/fdx_m1000_144k_2026-11-03"
PYTHON = sys.executable
SETTINGS = dict(
    model_id="M1000_128d", start_step=72000, target_steps=144000,
    steps_per_epoch=720, validation_every=720, patience_epochs=20,
    checkpoint_every=7200, recovery_every=500, validation_seed=17,
    monitor="loss", mode="min", min_delta=0.0, early_stopping=False,
)

sys.path.insert(0, str(PORTABLE))
from m1000.io import atomic_json, atomic_torch, digest, read_json, sha256
from m1000.masks import MultiMasks
from m1000.model import AxisSSL, setup
from m1000.order import BatchOrder
from m1000.update import equal_state, recover, restore, set_config, step_batch


def original_trainer():
    spec = importlib.util.spec_from_file_location("m1000_pinned_original_trainer", PORTABLE / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Use the original validation function verbatim, including the final short batch,
# sample weighting, seed 17 and preservation of the Torch random generators.
validate = original_trainer().validate


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return Path(path)


def config():
    return read_json(ROOT / "config.json")


def code_hashes():
    paths = [*sorted(ROOT.glob("*.py")), *sorted(ROOT.glob("*.sbatch")),
             PORTABLE / "train.py", *sorted((PORTABLE / "m1000").glob("*.py"))]
    return {str(p.relative_to(REPO)): sha256(p) for p in paths}


def verify_protocol(check_data=True):
    value = read_json(ROOT / "protocol.json")
    body = {k: v for k, v in value.items() if k != "signature"}
    if digest(body) != value["signature"] or value["settings"] != SETTINGS:
        raise ValueError("Continuation protocol or settings changed")
    for name, checksum in value["sources"].items():
        checked(REPO / name, checksum)
    checked(ROOT / "config.json", value["config_sha256"])
    checked(PARENT, PARENT_SHA256)
    if check_data:
        checked(DATA / "data.json", value["data_receipt_sha256"])
        for name, checksum in value["data_files"].items():
            checked(DATA / name, checksum)
    return value


def verify_parent(saved, cfg):
    if (saved.get("step") != SETTINGS["start_step"] or saved.get("arm") != "M1000"
            or saved.get("seed") != cfg["seed"] or saved.get("portable_signature") != PARENT_SIGNATURE):
        raise ValueError("Unrecognized 72,000-step parent checkpoint")
    for key, source_key in [("model_config", "model_config"), ("arm_config", "arm_config"), ("loss", "loss_config")]:
        if saved[source_key] != cfg[key]:
            raise ValueError(f"Parent {key} differs")
    check_optimizer(saved["optimizer_state_dict"], cfg)


def check_optimizer(state, cfg):
    for group in state["param_groups"]:
        if (group["lr"] != cfg["training"]["lr"] or group["weight_decay"] != cfg["training"]["weight_decay"]
                or tuple(group["betas"]) != (0.9, 0.999) or group["eps"] != 1e-8 or group.get("maximize", False)):
            raise ValueError("Optimizer hyperparameters differ from the trained recipe")


def load_data(cfg):
    train = np.load(DATA / "train.npy", mmap_mode="r", allow_pickle=False)
    val = np.load(DATA / "val.npy", mmap_mode="r", allow_pickle=False)
    if (train.shape != (23064, 19205) or val.shape != (2563, 19205)
            or train.dtype != np.float32 or val.dtype != np.float32
            or cfg["training"]["batch_size"] != 32
            or len(train) // cfg["training"]["batch_size"] != SETTINGS["steps_per_epoch"]):
        raise ValueError("Training/validation shape or epoch length changed")
    return train, val


def build(cfg, saved, device):
    setup(cfg["seed"])
    set_config(cfg)
    model = AxisSSL(cfg["model_config"], cfg["arm_config"], cfg["loss"],
                    cfg["training"]["activation_checkpointing"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"],
                                 weight_decay=cfg["training"]["weight_decay"])
    order = BatchOrder(saved["recovery_state"]["order"]["count"], cfg["training"]["batch_size"], cfg["seed"])
    masks = MultiMasks(cfg["model_config"]["n_genes"], cfg["arm_config"], cfg["seed"])
    model.load_state_dict(saved["training_state_dict"], strict=True)
    # AdamW's CPU step counters (and CPU moment tensors in CPU tests) can be
    # aliased by load_state_dict. A restored live optimizer must not modify the
    # in-memory checkpoint used to construct an independent comparison branch.
    optimizer.load_state_dict(deepcopy(saved["optimizer_state_dict"]))
    check_optimizer(optimizer.state_dict(), cfg)
    restore(saved["recovery_state"], order, masks)
    return model, optimizer, order, masks


def save_checkpoint(path, payload, signature):
    """Publish a checkpoint followed by its checksum receipt."""
    path = Path(path)
    atomic_torch(path, payload)
    atomic_json(path.with_suffix(".json"), dict(step=payload["step"], sha256=sha256(path), signature=signature))


def load_checkpoint(path, signature=None):
    path = Path(path)
    receipt = read_json(path.with_suffix(".json"))
    checked(path, receipt["sha256"])
    if signature is not None and receipt["signature"] != signature:
        raise ValueError("Checkpoint receipt belongs to a different continuation")
    value = torch.load(path, map_location="cpu", weights_only=False)
    if value["step"] != receipt["step"]:
        raise ValueError("Checkpoint and receipt disagree on step")
    if signature is not None and value.get("continuation_signature") != signature:
        raise ValueError("Checkpoint payload belongs to a different continuation")
    return value, receipt


def save_recovery(folder, payload, signature):
    """Keep a verified previous generation if latest publication is interrupted."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pt"
    if latest.exists() and latest.with_suffix(".json").exists():
        try:
            receipt = read_json(latest.with_suffix(".json"))
            checked(latest, receipt["sha256"])
        except (ValueError, OSError):
            # Do not replace the valid backup with an incomplete latest generation.
            load_checkpoint(folder / "previous.pt", signature)
        else:
            link = folder / f".previous.{os.getpid()}.tmp"
            link.unlink(missing_ok=True)
            os.link(latest, link)
            os.replace(link, folder / "previous.pt")
            atomic_json(folder / "previous.json", receipt)
    save_checkpoint(latest, payload, signature)


def load_recovery(folder, signature):
    errors = []
    for name in ["latest", "previous"]:
        path = Path(folder) / f"{name}.pt"
        receipt = path.with_suffix(".json")
        if not path.exists() and not receipt.exists():
            continue
        if not path.exists() or not receipt.exists():
            errors.append(f"{name}: incomplete checkpoint/receipt pair")
            continue
        try:
            value, receipt = load_checkpoint(path, signature)
            return value, dict(path=str(path), **receipt)
        except (ValueError, OSError, RuntimeError, EOFError) as error:
            errors.append(f"{name}: {error}")
    if errors:
        raise RuntimeError("No verified recovery state: " + "; ".join(errors))
    return None, None


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
