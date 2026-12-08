from __future__ import annotations

import os
import sys
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch
from fdx_m1000_144k_study.common import (
    AxisSSL, MultiMasks, BatchOrder, setup, set_config, step_batch, recover, restore,
    equal_state, build, validate, check_optimizer, load_data, atomic_json, atomic_torch,
    read_json, sha256, digest, checked, save_checkpoint, load_checkpoint,
    save_recovery, load_recovery, original_trainer,
)
from fdx_m1000_72k_study.common import (
    npz, write_csv, csv_rows, complete, receipt, full_precision,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OLD72 = REPO / "fdx_m1000_72k_study"
OLD144 = REPO / "fdx_m1000_144k_study"
AXIS = REPO / "fdx_axis_study"
EXT = AXIS / "extended_probes"
DATA = REPO / "fdx_pretraining_study/prepared"
RUN = ROOT / "runs/M1000_128d"
REPORT = REPO / "reports/fdx_m1000_288k_2026-11-04"
PYTHON = sys.executable
MODEL = "M1000_128d"
PARENT = OLD144 / "runs/M1000_128d/checkpoints/step_144000.pt"
PARENT_SHA = "3884b6e33acc938e3b388208818d5c03f144408289ff72ddf2bbd72ad73bd687"
PARENT_SIGNATURE = "03e62b3888dc3072ff9954eebb0c3ad1cc92d892ed7666af320a93f865fb82a2"
INHERITED_BEST = OLD144 / "runs/M1000_128d/checkpoints/step_143280.pt"
INHERITED_BEST_SHA = "f2a46c92e64f8f83ae032ff4fd03d084d3a59b55391829dbfcf06e4c47f0e7c7"
OLD_STEPS = [0,1800,3600,7200,18000,36000,45000,54000,63000,72000]
BASE_STEPS = sorted(OLD_STEPS + list(range(79200,144001,7200)) + [143280])
FUTURE_STEPS = list(range(151200,288001,7200))
SETTINGS = dict(model_id=MODEL, start_step=144000, target_steps=288000,
                steps_per_epoch=720, validation_every=720, checkpoint_every=7200,
                recovery_every=500, validation_seed=17, monitor="loss", mode="min", min_delta=0.0)


def cfg():
    return read_json(ROOT / "config.json")


def code_hashes():
    return {str(p.relative_to(REPO)):sha256(p)
            for p in [*sorted(ROOT.glob("*.py")), *sorted(ROOT.glob("*.sbatch"))]}


def scientific_hashes():
    names=["common.py","train.py","probes.py","pilot.py","prepare.py",
           "train.sbatch","pilot.sbatch","evaluate.sbatch"]
    return {str((ROOT/n).relative_to(REPO)):sha256(ROOT/n) for n in names}


def protocol_signature():
    return read_json(ROOT / "protocol.json")["signature"]


def verify_protocol(check_data=True):
    p = read_json(ROOT / "protocol.json")
    if digest({k:v for k,v in p.items() if k!="signature"}) != p["signature"] or p["settings"] != SETTINGS:
        raise ValueError("Continuation protocol changed")
    for name, checksum in p["sources"].items():
        checked(REPO / name, checksum)
    for name, checksum in p["inputs"].items():
        if check_data or not name.endswith(".npy"):
            checked(REPO / name, checksum)
    return p


def status(name, **values):
    value = dict(time=time.time(), job=os.environ.get("SLURM_JOB_ID"), **values)
    atomic_json(ROOT / "status" / f"{name}.json", value)
    print(dict(worker=name, **value), flush=True)


def parent_record():
    return dict(path=str(PARENT), sha256=PARENT_SHA, step=144000, signature=PARENT_SIGNATURE,
                inherited_best=dict(path=str(INHERITED_BEST),sha256=INHERITED_BEST_SHA,
                                    step=143280,signature=PARENT_SIGNATURE))


def validate_saved(saved, c, step):
    if saved["step"] != step or saved["seed"] != 0 or saved["arm"] != "M1000":
        raise ValueError("Checkpoint identity differs")
    for name, ck in [("model_config","model_config"),("arm_config","arm_config"),("loss_config","loss")]:
        if saved[name] != c[ck]:
            raise ValueError(f"Checkpoint configuration differs: {name}")
    if "training_config" in saved and saved["training_config"] != c["training"]:
        raise ValueError("Training settings differ")
    check_optimizer(saved["optimizer_state_dict"], c)


def planned_steps():
    steps = set(BASE_STEPS + FUTURE_STEPS)
    done = RUN / "done.json"
    if done.exists():
        value = read_json(done)
        if value["signature"] != protocol_signature() or value["step"] != 288000:
            raise ValueError("Training completion identity differs")
        steps.add(int(value["best"]["step"]))
    return sorted(steps)


def source_checkpoint(step):
    if step <= 144000:
        rows = read_json(ROOT / "prepared/checkpoints.json")
        if str(step) not in rows:
            raise ValueError(f"Unplanned historical checkpoint: {step}")
        return rows[str(step)]
    path = RUN / "checkpoints" / f"step_{step:06d}.pt"
    if not path.exists() or not path.with_suffix(".json").exists():
        return None
    r = read_json(path.with_suffix(".json"))
    if r["signature"] != protocol_signature() or r["step"] != step:
        raise ValueError("New checkpoint receipt differs")
    c = cfg()
    return dict(model_id=MODEL, embedding_dim=128, arm="M1000", step=step, seed=0,
                checkpoint=str(path), checkpoint_sha256=r["sha256"], source_signature=r["signature"],
                source_format="m1000_288k_continuation_v1", model_config=c["model_config"],
                arm_config=c["arm_config"], loss_config=c["loss"])


def load_model(step, device="cuda"):
    record = source_checkpoint(step)
    if record is None:
        raise FileNotFoundError(f"Checkpoint not ready: {step}")
    checked(record["checkpoint"], record["checkpoint_sha256"])
    saved = torch.load(record["checkpoint"], map_location="cpu", weights_only=False)
    c = cfg()
    validate_saved(saved, c, step)
    sig = saved.get("continuation_signature", saved.get("portable_signature"))
    if sig != record["source_signature"] or saved["format"] != record["source_format"]:
        raise ValueError("Checkpoint format or source signature differs")
    setup(0)
    model = AxisSSL(c["model_config"],c["arm_config"],c["loss"],False)
    model.load_state_dict(saved["training_state_dict"],strict=True)
    model.to(device).eval().requires_grad_(False)
    from fdx_axis_study.extended_probes.models import Adapter
    return Adapter(model,record,None), record


def result_folder(step):
    if step in OLD_STEPS:
        return OLD72 / "probes/M1000_128d" / f"step_{step:06d}"
    return ROOT / "probes/M1000_128d" / f"step_{step:06d}"


def probe_signature(record):
    return digest(dict(protocol=protocol_signature(),checkpoint=record["checkpoint_sha256"],embedding_dim=128))


def probe_complete(step, verify=False):
    folder = result_folder(step)
    value = complete(folder, verify=verify)
    if value is None:
        return False
    record = source_checkpoint(step)
    if value["source"]["checkpoint_sha256"] != record["checkpoint_sha256"]:
        raise ValueError("Probe result checkpoint differs")
    if step not in OLD_STEPS and value["signature"] != probe_signature(record):
        raise ValueError("Probe result protocol differs")
    if verify:
        for phase in ["p12","p3","p4"]:
            if complete(folder/phase) is None:
                raise ValueError("Probe phase incomplete")
    return True
