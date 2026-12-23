"""Audit the Git index, including staged blob contents, before the paper commit."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 10 * 1024**2
MODEL = "bring_your_own_data/assets/models/m1000_128d_best_validation_step558000/"
# These two binary files are the only exceptions for the frozen BYOD model.
MODEL_BINARIES = {
    MODEL + "checkpoints/M1000_128D_step_558000.pt":
        (17814036, "70fe0a12c3411c62a5fdd02b771684cb85ab78bb45ff41e42200f4ae3c77674a"),
    MODEL + "reference/synthetic_check.npz":
        (299977, "3419ef61c53264b6e32de5e7c9529022dfbe6b6e8d938dcb652d5bf71b36d810"),
}
PLOT_FIXTURE = "probes/m1000_trajectory/results/figure_verification/four_probes_probe2_between_0_to_576000.npz"
PLOT_FIXTURE_SHA256 = "00aa5c29e34273aa4c1cdd3676ac6210b958fa0131735db113dba0eac8529a55"
SUBJECT = re.compile(rb"\bTCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4}\b|\bGSM\d{5,}\b")
SECRET = re.compile(rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|\b(?:ghp_|github_pat_)[a-zA-Z0-9_]{36,}")
SYNTHETIC = {"bring_your_own_data/examples/expression.csv", "bring_your_own_data/examples/outcomes.csv"}
LOCAL_PATH = re.compile(rb"(?i)/(?:users|home|hpc|gpfs)/|[a-z]:\\users\\")
ABSOLUTE_PROBE_PATH = re.compile(rb'"\s*:\s*"(?:/|[A-Za-z]:[\\/])')


def git(*args, **kwargs):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, stdout=subprocess.PIPE, **kwargs).stdout


def audit():
    entries = {}
    issues = []
    for line in git("ls-files", "--stage", "-z").split(b"\0"):
        if not line:
            continue
        meta, raw = line.split(b"\t", 1)
        mode, digest, stage = meta.decode().split()
        path = os.fsdecode(raw)
        if stage != "0":
            issues.append(f"{path}: unresolved merge stage")
        entries[path] = (mode, digest)
    if not entries:
        raise ValueError("Empty Git index")
    if "LICENSE.md" not in entries or entries["LICENSE.md"] != entries.get("bring_your_own_data/LICENSE.md"):
        issues.append("The repository and BYOD package must contain the same license")
    paths = b"\0".join(os.fsencode(p) for p in entries) + b"\0"
    ignored = subprocess.run(["git","-C",str(ROOT),"check-ignore","--no-index","--stdin","-z"],
                             input=paths, stdout=subprocess.PIPE)
    if ignored.returncode not in (0,1):
        raise RuntimeError("git check-ignore failed")
    issues.extend(f"{os.fsdecode(p)}: excluded by Git rules" for p in ignored.stdout.split(b"\0") if p)
    objects = list(dict.fromkeys(x[1] for x in entries.values()))
    sizes = {h:int(s) for h,t,s in (row.split() for row in git("cat-file","--batch-check",
             input=("\n".join(objects)+"\n").encode()).decode().splitlines()) if t=="blob"}
    lock_path = "bring_your_own_data/assets/release.json"
    if lock_path not in entries:
        raise ValueError(f"Missing staged release manifest: {lock_path}")
    inference = json.loads(git("cat-file", "blob", entries[lock_path][1]))["inference"]["members"]
    expected_model = {MODEL + name: checksum for name, checksum in inference.items()}
    staged_model = {name for name in entries if name.startswith("bring_your_own_data/assets/models/")}
    if len(expected_model) != 13 or set(expected_model) != staged_model:
        issues.append("The staged BYOD model inventory differs from the 13 release files")
    ranking = []
    with subprocess.Popen(["git","-C",str(ROOT),"cat-file","--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        for path,(mode,oid) in entries.items():
            parts = PurePosixPath(path).parts
            if 'archive' in parts[:-1] or parts[0] in {'BYOD','release_assets','paper_outputs'}:
                issues.append(f"{path}: local-only directory")
            pinned = MODEL_BINARIES.get(path)
            if not pinned and path != PLOT_FIXTURE and path.lower().endswith((".pt", ".pth", ".ckpt", ".safetensors", ".npy", ".npz",
                              ".pkl", ".pickle", ".gz", ".zip", ".tar", ".h5", ".hdf5", ".parquet")):
                issues.append(f"{path}: release-download format")
            size = sizes.get(oid)
            if size is None or (pinned and size != pinned[0]) or (not pinned and size > LIMIT):
                issues.append(f"{path}: unexpected object size {size}")
                continue
            ranking.append((size,path))
            reader.stdin.write((oid+"\n").encode())
            reader.stdin.flush()
            header = reader.stdout.readline().decode().split()
            if header != [oid,"blob",str(size)]:
                raise RuntimeError("Git index changed during audit")
            data = reader.stdout.read(size)
            if reader.stdout.read(1) != b"\n":
                raise RuntimeError("Invalid Git object framing")
            if pinned and (mode != "100644" or hashlib.sha256(data).hexdigest() != pinned[1]):
                issues.append(f"{path}: expected the exact epoch-775 release file")
            if path in expected_model and hashlib.sha256(data).hexdigest() != expected_model[path]:
                issues.append(f"{path}: bytes differ from the staged inference manifest")
            if path == PLOT_FIXTURE and hashlib.sha256(data).hexdigest() != PLOT_FIXTURE_SHA256:
                issues.append(f"{path}: aggregate probe fixture differs from its release identity")
            if mode == "120000":
                target = os.fsdecode(data)
                normalized = posixpath.normpath(posixpath.join(posixpath.dirname(path),target))
                if target.startswith("/") or normalized.startswith("../") or normalized not in entries or entries[normalized][0] == "120000":
                    issues.append(f"{path}: unresolved or nonlocal symlink")
            elif mode not in ("100644","100755"):
                issues.append(f"{path}: unexpected Git mode {mode}")
            # Check verbatim paths in exported Illustrator metadata and probe source references.
            if ((path.lower().endswith(".pdf") and LOCAL_PATH.search(data))
                    or (path.startswith("probes/") and path.endswith(".json") and ABSOLUTE_PROBE_PATH.search(data))):
                issues.append(f"{path}: remove local filesystem paths from the export")
            if pinned or PurePosixPath(path).suffix.lower() in {".pdf",".png",".npz"}:
                continue
            if SECRET.search(data) or SUBJECT.search(data):
                issues.append(f"{path}: contains a credential signature or individual study accession")
            if path.endswith(".csv") and path not in SYNTHETIC:
                header = next(csv.reader(io.StringIO(data.decode("utf-8-sig"))),[])
                if {"sample_id","patient_id","bcr_patient_barcode","submitter_id"} & {s.lower() for s in header}:
                    issues.append(f"{path}: individual-level identifier column")
            if path.endswith(".ipynb"):
                if any(c.get("outputs") for c in json.loads(data)["cells"]):
                    issues.append(f"{path}: notebook contains saved output")
        reader.stdin.close()
    for path in sorted(MODEL_BINARIES.keys() - entries.keys()):
        issues.append(f"{path}: missing BYOD asset")
    result = {"files":len(entries), "bytes":sum(s for s,_ in ranking), "blob_limit":LIMIT,
              "largest":[{"bytes":s,"path":p} for s,p in sorted(ranking,reverse=True)[:12]],"issues":issues}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Git index: {result['files']} files, {result['bytes']:,} bytes")
        for issue in result["issues"]:
            print(issue)
    raise SystemExit(bool(result["issues"]))
