"""The study references verified inputs; it never writes into existing runs."""
from pathlib import Path
import os
import time

from fdx_probes.common import REPO, atomic_json, checked, digest, load_module, read_json, sha256

ROOT = Path(__file__).resolve().parent
SOURCE = REPO / "fdx_1000epoch_lr1e-4"


def config():
    return read_json(ROOT / "config.json")


def core():
    return load_module(SOURCE / "vendor/train_core.py", "fdx_study_training_core")


def atomic_torch(path, payload):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    with tmp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def protocol(create=False):
    from fdx_probes.common import verify_protocol
    parent = verify_protocol()
    path = ROOT / "protocol.json"
    if not path.exists():
        if not create:
            raise RuntimeError("Study protocol must be frozen before work")
        files = [ROOT / "config.json", *ROOT.glob("*.py"), *ROOT.glob("*.sbatch"),
                 *(ROOT / "tests").glob("*.py"), SOURCE / "vendor/model.py", SOURCE / "vendor/train_core.py",
                 SOURCE / "config/experiment.json"]
        files += [SOURCE / "metadata" / name for name in ("input_hashes.json", "gene_names.txt", "preprocessing.json", "train_val_split.json")]
        atomic_json(path, {"created_at": time.time(), "name": config()["name"], "probe_protocol": digest(parent),
                          "config": config(), "protected_files": {str(p): sha256(p) for p in files}})
    manifest = read_json(path)
    if manifest["probe_protocol"] != digest(parent):
        raise ValueError("Probe protocol changed")
    for name, checksum in manifest["protected_files"].items():
        checked(name, checksum)
    return manifest


def storage_guard():
    import subprocess
    from fdx_probes.common import storage_guard as probe_storage_guard
    probe_storage_guard()
    used = int(subprocess.check_output(["du", "-s", "-B1", str(ROOT)], text=True, timeout=60).split()[0])
    if used > config()["storage_budget_gib"] * 1024**3:
        raise RuntimeError("Study storage limit reached; no automatic deletion")
    return used
