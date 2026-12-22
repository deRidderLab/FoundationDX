"""Coordinate independent checkpoint tasks and verify their saved outputs."""

import csv
import errno
import math
import os
from io import StringIO
from tempfile import NamedTemporaryFile, TemporaryDirectory
from pathlib import Path

from .contract import (
    BASE_CODE, CANONICAL, COMPARISON_CODE, HOME, PROBES, PROBE_CODE, SCHEMA, PaperSource,
    identity, input_path, json_bytes, own_code, read_json, selected_checkpoints, sha256, source_record, workspace_path,
)


FILES = {
    "pathway_neighbors": {"summary.json", "cancer_summary.json", "pathway.npz", "bootstrap.npz", "quality.json"},
    "patient_matching": {"summary.json", "cancer_summary.json", "energies.npz"},
    "pathway_recovery": {"summary.json", "scores.npz", "pathways.csv.gz"},
    "patient_retrieval": {"summary.json", "patient_scores.csv.gz"},
}


def output_root(path):
    path = workspace_path(path)
    protected = [HOME / name for name in ("Pretraining", "probes", "pretraining_comparisons", "archive")]
    if any(path.is_relative_to(folder) or folder.is_relative_to(path) for folder in protected):
        raise ValueError(f"Choose a dedicated output folder outside the installed sources: {path}")
    return path


def write_once(path, payload):
    path = workspace_path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=".probe-", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(payload)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"A different output already exists: {path}") from None
    finally:
        temp.unlink()


def install_plan(path, plan):
    root = output_root(path)
    root.mkdir(parents=True, exist_ok=True)
    write_once(root / "plan.json", json_bytes(dict(run_id=identity(plan), plan=plan)))


def load_plan(path):
    root = output_root(path)
    signed = read_json(workspace_path(root / "plan.json"))
    plan = signed["plan"]
    if plan.get("schema") != SCHEMA or identity(plan) != signed["run_id"]:
        raise ValueError(f"Invalid scoring plan: {root / 'plan.json'}")
    if (not plan["probes"] or not set(plan["probes"]).issubset(PROBES)
            or len(plan["probes"]) != len(set(plan["probes"])) or not plan["checkpoints"]):
        raise ValueError(f"Invalid probe or checkpoint list: {root / 'plan.json'}")
    return root, plan, signed["run_id"]


def task_key(plan, run_id, number, probe):
    checkpoint = plan["checkpoints"][number]
    return dict(schema=SCHEMA, run_id=run_id, index=number, probe=probe, arm=checkpoint["arm"],
                step=checkpoint["step"], checkpoint_sha256=checkpoint["checkpoint"]["sha256"])


def task_folder(root, number, probe):
    return workspace_path(root / "by_checkpoint" / f"{number:04d}" / probe)


def verify_task(folder, key):
    if not folder.exists():
        return None
    receipt = read_json(workspace_path(folder / "done.json"))
    if receipt["key"] != key or set(receipt["files"]) != FILES[key["probe"]] or not receipt["model_fingerprint"]:
        raise ValueError(f"Scoring result does not match the requested task: {folder}")
    for name, checksum in receipt["files"].items():
        if sha256(workspace_path(folder / name)) != checksum:
            raise ValueError(f"Changed scoring artifact: {folder / name}")
    return receipt


def commit_task(folder, stage, key, fingerprint):
    files = {path.name: sha256(path) for path in stage.iterdir()}
    if set(files) != FILES[key["probe"]]:
        raise ValueError(f"Scorer produced unexpected artifacts for {key['probe']}: {sorted(files)}")
    read_summary(stage, key["probe"])
    (stage / "done.json").write_bytes(json_bytes(dict(key=key, model_fingerprint=fingerprint, files=files)))
    try:
        os.rename(stage, folder)
    except OSError as error:
        if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or verify_task(folder, key) is None:
            raise


def read_summary(folder, probe):
    rows = read_json(workspace_path(folder / "summary.json"))
    if not rows or any(row["probe"] != probe or not math.isfinite(row["value"]) for row in rows):
        raise ValueError(f"Unexpected or undefined summary in {folder}")
    return rows


def check_runtime(plan, checkpoint):
    source = PaperSource()
    registry, rows, extra = selected_checkpoints(plan["study"], [checkpoint["arm"]], [checkpoint["step"]], source)
    if registry != plan["registry"] or rows != [checkpoint] or any(plan["sources"][k] != v for k, v in extra.items()):
        raise ValueError("The registered checkpoint or its registry changed after planning")
    code = {*BASE_CODE, *(key for probe in plan["probes"] for key in PROBE_CODE[probe])}
    if plan["study"] == "comparisons":
        code.update(COMPARISON_CODE)
    if set(plan["historical_code"]) != code:
        raise ValueError("The plan does not contain the registered model and method code")
    for logical, file in plan["historical_code"].items():
        if file != source_record(source, logical):
            raise ValueError(f"Historical code changed after planning: {logical}")
    if plan["local_code"] != own_code(plan["study"]):
        raise ValueError("The score entry point or local model code changed after planning")
    if plan["study"] == "trajectory" and input_path(plan["sources"]["canonical_config"]) != CANONICAL / "config.json":
        raise ValueError("The planned model config is outside the canonical pretrained model bundle")


def score(path, number, device):
    from .runtime import configure_device, historical_runtime, load_adapter

    root, plan, run_id = load_plan(path)
    if not 0 <= number < len(plan["checkpoints"]):
        raise ValueError(f"Checkpoint index must be between 0 and {len(plan['checkpoints']) - 1}")
    pending = []
    for probe in plan["probes"]:
        key = task_key(plan, run_id, number, probe)
        folder = task_folder(root, number, probe)
        if verify_task(folder, key) is None:
            pending.append((key, folder))
    if not pending:
        return dict(index=number, state="complete", reused=True)
    checkpoint = plan["checkpoints"][number]
    check_runtime(plan, checkpoint)
    data = {logical: input_path(file) for logical, file in plan["data"].items()}
    device = configure_device(device)
    from .measure import score_probe

    with historical_runtime(plan, root):
        adapter = load_adapter(plan, checkpoint, device)
        fingerprint = adapter.fingerprint(full=True)
        for key, folder in pending:
            if verify_task(folder, key) is not None:
                continue
            probe = key["probe"]
            print(f"Scoring {checkpoint['arm']} step {checkpoint['step']} · {probe}", flush=True)
            folder.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=f".{probe}-", dir=folder.parent) as temp:
                stage = Path(temp)
                score_probe(probe, adapter, data, stage)
                if adapter.fingerprint(full=True) != fingerprint:
                    raise ValueError("Scoring changed the frozen model state")
                commit_task(folder, stage, key, fingerprint)
    return dict(index=number, state="complete", reused=False)


def inspect(path, *, collecting=False):
    root, plan, run_id = load_plan(path)
    summaries, pending = [], []
    receipts = []
    completed = 0
    for index, _ in enumerate(plan["checkpoints"]):
        missing, fingerprints = [], set()
        for probe in plan["probes"]:
            key = task_key(plan, run_id, index, probe)
            folder = task_folder(root, index, probe)
            verified = verify_task(folder, key)
            if verified is None:
                missing.append(probe)
                continue
            fingerprints.add(verified["model_fingerprint"])
            completed += 1
            if collecting:
                for values in read_summary(folder, probe):
                    summaries.append(dict(values, study=plan["study"], arm=key["arm"], step=key["step"],
                                          checkpoint_sha256=key["checkpoint_sha256"], index=index))
                receipt = folder / "done.json"
                receipts.append(dict(path=str(receipt.relative_to(root)), sha256=sha256(receipt)))
        if len(fingerprints) > 1:
            raise ValueError(f"Probe results for checkpoint index {index} used different models")
        if missing:
            pending.append(dict(index=index, probes=missing))
    status = dict(run_id=run_id, completed=completed, total=len(plan["checkpoints"]) * len(plan["probes"]), pending=pending)
    if not collecting:
        return status
    if pending:
        indices = ",".join(str(item["index"]) for item in pending)
        raise ValueError(f"Scoring results are incomplete. Pending checkpoint indices: {indices}")
    summary_csv = root / "summary.csv"
    stream = StringIO(newline="")
    fields = list(dict.fromkeys(key for entry in summaries for key in entry))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summaries)
    write_once(summary_csv, stream.getvalue().encode())
    write_once(root / "collection.json", json_bytes(dict(status, receipts=receipts, summary_sha256=sha256(summary_csv),
                                                       summary_rows=len(summaries))))
    return dict(status, summary_rows=len(summaries), output=str(summary_csv))
