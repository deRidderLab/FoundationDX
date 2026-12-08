#!/usr/bin/env python3
"""Preview or submit the mutation benchmark in the isolated package."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import getpass
import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SLURM_LOGS = ROOT / "logs/slurm"
SUBMISSION = ROOT / "state/submission.json"
GPU = "gpu:2g.20gb:1"


def stages(args) -> list[dict]:
    if args.verify_only:
        return [{"name": "verify", "partition": "cpu", "cpus": 4, "mem": "32G", "time": "08:00:00"}]
    return [
        {"name": "prepare", "partition": "cpu", "cpus": 4, "mem": "32G", "time": "04:00:00"},
        {"name": "smoke", "partition": "gpu", "cpus": 4, "mem": "32G", "time": "01:00:00", "after": "prepare"},
        {
            "name": "embed", "partition": "gpu", "cpus": 4, "mem": "32G", "time": "08:00:00",
            "array": f"{args.extract_indices or '0-15'}%4", "after": "smoke",
        },
        {
            "name": "fit", "partition": "gpu", "cpus": 4, "mem": "64G", "time": "24:00:00",
            "array": f"{args.fit_indices or '0-99'}%8", "after": "embed",
        },
        {"name": "collect", "partition": "cpu", "cpus": 4, "mem": "32G", "time": "08:00:00", "after": "fit"},
    ]


def command(stage: dict, jobs: dict, bootstrap: bool) -> list[str]:
    name = stage["name"]
    log_id = "%A_%a" if "array" in stage else "%j"
    logs = SLURM_LOGS / f"{name}_{log_id}"
    result = [
        "sbatch", "--parsable", f"--job-name=m1000_mutation_{name}", f"--partition={stage['partition']}",
        f"--cpus-per-task={stage['cpus']}", f"--mem={stage['mem']}", f"--time={stage['time']}",
        f"--chdir={ROOT}", f"--output={logs}.out", f"--error={logs}.err",
    ]
    if stage["partition"] == "gpu":
        result.append(f"--gres={GPU}")
    if "array" in stage:
        result.append(f"--array={stage['array']}")
    if "after" in stage:
        upstream = stage["after"]
        result.extend([f"--dependency=afterok:{jobs.get(upstream, '<' + upstream + '-job-id>')}", "--kill-on-invalid-dep=yes"])
    result.extend([str(ROOT / "slurm/worker.sh"), name])
    if name == "prepare" and bootstrap:
        result.append("--bootstrap")
    return result


def save_submission(content: dict) -> None:
    temporary = SUBMISSION.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(SUBMISSION)


def launch(args) -> None:
    SLURM_LOGS.mkdir(parents=True, exist_ok=True)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    with SUBMISSION.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if SUBMISSION.is_file():
            previous = json.loads(SUBMISSION.read_text())["jobs"]
            if previous:
                queued = subprocess.check_output(
                    ["squeue", "--noheader", "--user", getpass.getuser(), "--format=%i"],
                    text=True,
                ).split()
                active = sorted({job.split("_", 1)[0] for job in queued} & set(previous.values()))
                if active:
                    raise SystemExit(f"Previous mutation jobs are still active: {active}")
        jobs = {}
        record = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "status": "submitting",
            "jobs": jobs,
            "commands": {},
        }
        for stage in stages(args):
            cmd = command(stage, jobs, args.bootstrap)
            name = stage["name"]
            print(shlex.join(cmd), flush=True)
            record["commands"][name] = cmd
            try:
                job = subprocess.check_output(cmd, text=True).strip().split(";", 1)[0]
                if not job.isdigit():
                    raise ValueError(f"Unexpected sbatch response {job!r}")
            except Exception:
                record["status"] = "submission_failed"
                save_submission(record)
                raise
            jobs[name] = job
            save_submission(record)
            print(f"[SUBMITTED] {name} {job}", flush=True)
        record["status"] = "submitted"
        save_submission(record)


def array_indices(value: str, maximum: int) -> str:
    try:
        indices = [int(part) for part in value.split(",")]
        if not indices or len(indices) != len(set(indices)) or min(indices) < 0 or max(indices) > maximum:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(f"Enter distinct comma-separated indices from 0 to {maximum}") from None
    return ",".join(str(index) for index in sorted(indices))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--submit", action="store_true")
    parser.add_argument("--bootstrap", action="store_true", help="Import the source benchmark on first use")
    parser.add_argument("--verify-only", action="store_true", help="Submit only the standalone release verification")
    parser.add_argument("--extract-indices", type=lambda value: array_indices(value, 15))
    parser.add_argument("--fit-indices", type=lambda value: array_indices(value, 99))
    args = parser.parse_args()
    if args.verify_only and (args.bootstrap or args.extract_indices or args.fit_indices):
        parser.error("--verify-only runs independently of bootstrap and retry selections")
    if args.bootstrap and (args.extract_indices or args.fit_indices):
        parser.error("Use the full set of tasks for bootstrap")
    if args.dry_run:
        for stage in stages(args):
            print(shlex.join(command(stage, {}, args.bootstrap)))
    else:
        launch(args)


if __name__ == "__main__":
    main()
