"""Versioned files and read-only reuse of the verified ARCHS4 cache."""
import sys
import os
import getpass
from pathlib import Path
import csv
import subprocess
import time

import numpy as np

from fdx_probes.common import atomic_json, checked, digest, locked, read_json, sha256
from fdx_pretraining_study.common import atomic_torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
CACHE = REPO / "fdx_pretraining_study/prepared"
PYTHON = sys.executable


def config():
    cfg = read_json(ROOT / "config.json")
    cfg["arms"] = {f"{objective}_{backbone}": dict(cfg["views"], objective=objective, backbone=backbone)
                   for objective in cfg["objectives"] for backbone in cfg["backbones"]}
    return cfg


def source_files():
    files = [ROOT / "config.json", ROOT / "README.md", ROOT / "confirmation_samples.json",
             *ROOT.glob("*.py"), *ROOT.glob("*.sbatch"), *(ROOT / "tests").glob("*.py")]
    for folder in ("fdx_pretraining_study", "fdx_probes", "fdx_probes/context_v2", "fdx_probes/followup"):
        files.extend((REPO / folder).glob("*.py"))
    files.extend((REPO / "fdx_1000epoch_lr1e-4/vendor").glob("*.py"))
    files += [REPO / "fdx_probes/protocol.json", REPO / "fdx_probes/config.json",
              REPO / "fdx_probes/context_v2/protocol.json", CACHE / "data.json"]
    return sorted(set(files))


def protocol(create=False):
    path = ROOT / "protocol.json"
    if not path.exists():
        if not create:
            raise RuntimeError("Freeze the new protocol after correctness checks and before GPU work")
        from fdx_probes.common import verify_protocol
        parent = verify_protocol()
        from .reserve import freeze_samples
        freeze_samples()
        atomic_json(path, {"name": config()["name"], "created_at": time.time(), "config": config(),
                          "parent_probe_protocol": digest(parent),
                          "protected_files": {str(p): sha256(p) for p in source_files()}})
    saved = read_json(path)
    for name, checksum in saved["protected_files"].items():
        checked(name, checksum)
    return saved


def load_data():
    receipt = read_json(CACHE / "data.json")
    for name, checksum in receipt["files"].items():
        checked(CACHE / name, checksum)
    values = tuple(np.load(CACHE / name, mmap_mode="r", allow_pickle=False) for name in ("train.npy", "val.npy"))
    if list(values[0].shape) != receipt["train_shape"] or list(values[1].shape) != receipt["validation_shape"]:
        raise ValueError("Native data dimensions changed")
    if values[0].shape[1] != config()["model_config"]["n_genes"]:
        raise ValueError("Native gene count differs")
    return values


def storage_guard():
    """Read quota without writing the older experiment's status files."""
    cfg = config()
    used = int(subprocess.check_output(["du", "-s", "-B1", str(ROOT)], text=True, timeout=60).split()[0])
    if used > cfg["storage_budget_gib"] * 1024**3:
        raise RuntimeError("New study storage cap reached")
    error = None
    for attempt in range(3):
        try:
            raw = subprocess.check_output(["mmlsquota", "-Y", "-e", "-v", "-u", getpass.getuser(), os.environ["M1000_GPFS_FILESYSTEM"]], text=True, timeout=60)
            rows = list(csv.reader(raw.splitlines(), delimiter=":"))
            header = next(row for row in rows if "HEADER" in row)
            row = next(row for row in rows if row[0] == header[0] and "HEADER" not in row)
            quota = dict(zip(header, row))
            available = (int(quota["blockQuota"]) - int(quota["blockUsage"]) - int(quota["blockInDoubt"])) * 1024
            if available < cfg["reserve_home_gib"] * 1024**3:
                raise RuntimeError("Home quota reserve is unavailable")
            result = {"time": time.time(), "study_bytes": used, "available_bytes": available}
            atomic_json(ROOT / "status/storage.json", result)
            return result
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            error = exc
            if attempt < 2:
                time.sleep(5)
    raise RuntimeError("Unable to verify quota") from error
