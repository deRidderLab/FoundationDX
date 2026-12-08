"""Isolated IO and provenance. Nothing in either live training run is written."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import getpass
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OLD = REPO / "fdx_thermometers"
PYTHON = sys.executable


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=_numeric_json) + "\n")
    os.replace(temp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, default=_numeric_json).encode()).hexdigest()


def _numeric_json(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


@contextlib.contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def progress(stage, **kwargs):
    value = {"stage": stage, "time": time.time(), "job_id": os.environ.get("SLURM_JOB_ID"), **kwargs}
    atomic_json(ROOT / "status/progress.json", value)
    print(json.dumps(value), flush=True)


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")


def config():
    return read_json(ROOT / "config.json")


def verify_protocol():
    manifest = read_json(ROOT / "protocol.json")
    for path, checksum in manifest["protected_files"].items():
        checked(path, checksum)
    return manifest


def storage_guard():
    import csv
    cfg = config()
    size = int(subprocess.check_output(["du", "-s", "-B1", str(ROOT)], text=True).split()[0])
    if size > cfg["storage_budget_gib"] * 1024**3:
        raise RuntimeError("Probe storage cap exceeded; no files deleted")
    command = ["mmlsquota", "-Y", "-e", "-v", "-u", getpass.getuser(), os.environ["M1000_GPFS_FILESYSTEM"]]
    error = None
    for attempt in range(3):
        try:
            output = subprocess.check_output(command, text=True, timeout=60)
            rows = list(csv.reader(output.splitlines(), delimiter=":"))
            header = next(row for row in rows if "HEADER" in row)
            values = next(row for row in rows if row[0] == header[0] and "HEADER" not in row)
            quota = dict(zip(header, values))
            available = (int(quota["blockQuota"]) - int(quota["blockUsage"]) - int(quota["blockInDoubt"])) * 1024
            if available < cfg["reserve_home_gib"] * 1024**3:
                raise RuntimeError("Insufficient home reserve")
            atomic_json(ROOT / "status/storage.json", {"bytes": size, "available_bytes": available, "time": time.time()})
            return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            error = exc
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("Quota could not be verified after three attempts; refusing new output") from error
