"""Stage and verify the checksum-bound 64D pretraining comparisons runtime in a separate directory."""
import argparse
import contextlib
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AXIS = "fdx_axis_study"
EXPORT = "lejepa_probe_export_2026-12-01/"
EXPORT_ALIASES = {
    "fdx_attention_study/biology/prepared/programs.json": (
        "fdx_attention_study/biology/export/selected_attention/programs.json",
        "fdx_attention_study/biology/views/export/selected_attention/programs.json",
    ),
}
PROTOCOL = f"{AXIS}/science_protocol.json"
DATA = "fdx_pretraining_study/prepared"
MARKER = ".m1000-axis-replay.json"
EXTRA = [f"{pkg}/__init__.py" for pkg in (AXIS, "fdx_attention_study", "fdx_attention_study/pooling",
                                          "fdx_pretraining_study", "fdx_probes")]
EXTRA += [f"{AXIS}/{name}.py" for name in ("__main__", "common", "inventory")]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root, name, allow_internal_links=False):
    rel = Path(name)
    if not rel.parts or rel.is_absolute() or ".." in rel.parts or ".git" in rel.parts:
        raise ValueError(f"Unexpected member {name}")
    path = root / rel
    if not path.resolve().is_relative_to(root) or (not allow_internal_links and
            any(p.is_symlink() for p in (path, *path.parents) if root in p.parents)):
        raise ValueError(f"Unexpected link in {path}")
    return path


def requirements():
    with (ROOT / "probes/provenance/files.csv").open(newline="") as stream:
        installed = {r["source"]: r for r in csv.DictReader(stream)}
    row = installed[PROTOCOL]
    sealed = safe_path(ROOT, row["path"])
    if checksum(sealed) != row["sha256"]:
        raise ValueError("Active science protocol differs from its release identity")
    manifest = json.loads(sealed.read_bytes())
    # Historical verify_protocol() opens keys relative to its working directory.
    anchor = f"{AXIS}/config.json"
    roots = [p[:-len(anchor)] for p in manifest["files"] if p == anchor or p.endswith("/" + anchor)]
    if len(roots) != 1:
        raise ValueError("Science protocol must identify one historical experiment root")
    prefix = roots[0]
    expected = {}
    for original, digest in manifest["files"].items():
        if not original.startswith(prefix):
            raise ValueError(f"Unrecognized protocol path: {original}")
        name = original[len(prefix):]
        safe_path(ROOT, name)
        if name in expected or (name in installed and digest not in (installed[name]["sha256"], installed[name]["source_sha256"])):
            raise ValueError(f"Conflicting release fingerprint: {name}")
        expected[name] = digest
    rebased = dict(manifest, files=dict(expected))
    expected.update({name: installed[name]["sha256"] for name in EXTRA})
    return installed, expected, rebased


def candidates(name, row, mirror, export, overlay):
    if row:
        path = safe_path(ROOT, row["path"], allow_internal_links=True)
        if path.is_file():
            yield lambda: path.open("rb")
        if overlay:
            # Earlier replacement archives used the original installation layout.
            current = row["path"]
            legacy = current.replace("pretraining_comparisons/training/fdx_pretraining_comparisons/",
                                     "axis_study/training/fdx_axis_study/").replace(
                                         "probes/pretraining_comparisons/", "probes/axis_models/")
            for member in dict.fromkeys((current, legacy)):
                if member in overlay.NameToInfo:
                    yield lambda member=member: overlay.open(member)
    if mirror:
        path = safe_path(mirror, name)
        if path.is_file():
            yield lambda: path.open("rb")
    if export:
        # The archival copies still have to match the required member digest.
        for source in (name, *EXPORT_ALIASES.get(name, ())):
            member = EXPORT + source
            if member in export.NameToInfo:
                yield lambda member=member: export.open(member)


def stage_one(name, expected, work, sources):
    target = safe_path(work, name)
    if target.exists():
        if checksum(target) != expected:
            raise ValueError(f"Changed staged file: {name}")
        return True
    for get_stream in sources:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            candidate = Path(tmp) / "candidate"
            h = hashlib.sha256()
            with get_stream() as src, candidate.open("xb") as out:
                while data := src.read(1024 * 1024):
                    h.update(data)
                    out.write(data)
            if h.hexdigest() != expected:
                continue
            try:
                target.hardlink_to(candidate)
            except FileExistsError:
                if checksum(target) != expected:
                    raise ValueError(f"Conflicting staged file: {name}")
            return True
    return False


def verify_or_stage(args):
    installed, expected, protocol = requirements()
    work = args.work.resolve()
    arm = protocol["config"]["arms"].get(args.arm)
    if arm is None or arm["slots"] != 1 or arm.get("legacy"):
        raise ValueError("Choose a registered single-slot native arm, e.g. M1000. B, J and R need archived replay anchors.")
    stage = args.command == "stage"
    if work == ROOT or ROOT in work.parents:
        raise ValueError("Use a separate scratch workspace outside this Git checkout")
    marker = work / MARKER
    record = {"arm": args.arm, "science_protocol_sha256": installed[PROTOCOL]["sha256"]}
    if stage and not work.exists():
        work.mkdir(parents=True)
    if stage and not marker.exists() and not any(work.iterdir()):
        with marker.open("x") as stream:
            json.dump(record, stream)
    if marker.is_symlink() or not marker.is_file() or json.loads(marker.read_bytes()) != record:
        raise ValueError("Use a new empty directory or a staging directory created for this arm and protocol")
    protocol_path = safe_path(work, PROTOCOL)
    if stage and not protocol_path.exists():
        protocol_path.parent.mkdir(parents=True, exist_ok=True)
        with protocol_path.open("x") as stream:
            json.dump(protocol, stream, sort_keys=True, indent=2)
            stream.write("\n")
    if json.loads(protocol_path.read_bytes()) != protocol:
        raise ValueError("Rebased science protocol mismatch")
    with contextlib.ExitStack() as stack:
        export = stack.enter_context(zipfile.ZipFile(args.export)) if stage and args.export else None
        overlay = stack.enter_context(zipfile.ZipFile(args.overlay)) if stage and args.overlay else None
        mirror = args.mirror.resolve() if stage and args.mirror else None
        missing = []
        verified = 0

        def check(name, digest):
            nonlocal verified
            path = safe_path(work, name)
            if stage:
                ok = stage_one(name, digest, work, candidates(name, installed.get(name), mirror, export, overlay))
            else:
                ok = path.is_file() and checksum(path) == digest
            if ok:
                verified += 1
            else:
                missing.append(name)
            return ok

        for name, digest in sorted(expected.items()):
            check(name, digest)
        data = f"{DATA}/data.json"
        if data not in missing:
            checksums = json.loads((work / data).read_bytes())["files"]
            for name in ("train.npy", "val.npy"):
                check(f"{DATA}/{name}", checksums[name])
        else:
            missing.extend(f"{DATA}/{name}" for name in ("train.npy", "val.npy"))
    print(json.dumps({"arm": args.arm, "scientific_members": len(protocol["files"]), "verified": verified,
                      "missing_or_wrong_digest": missing, "ready": not missing}, indent=2), flush=True)
    return not missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for action in ("stage", "check", "train"):
        item = subs.add_parser(action)
        item.add_argument("--work", type=Path, required=True)
        item.add_argument("--arm", default="M1000")
        if action == "stage":
            item.add_argument("--mirror", type=Path, help="Authorized source root containing the original relative paths")
            item.add_argument("--export", type=Path, help="Original probe_export_2026-12-01.zip")
            item.add_argument("--overlay", type=Path, help="Curated single_slot_replacements.zip")
        if action == "train":
            item.add_argument("--minutes", type=int, default=240, choices=range(6, 241), metavar="6..240")
    args = parser.parse_args()
    if not verify_or_stage(args):
        return 2
    if args.command == "train":
        import torch
        n = torch.cuda.device_count()
        print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} visible_devices={n}", flush=True)
        if n != 1 or "A100" not in torch.cuda.get_device_name(0):
            raise RuntimeError("The registered training run requires exactly one visible NVIDIA A100")
        env = os.environ.copy()
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = env.get("SLURM_CPUS_PER_TASK", "4")
        for name in ("MPLCONFIGDIR", "XDG_CACHE_HOME"):
            env[name] = str(args.work.resolve() / ".cache" / name.lower())
        env.pop("PYTHONPATH", None)
        subprocess.run([sys.executable, "-B", "-m", AXIS, "train", "--arm", args.arm,
                        "--minutes", str(args.minutes)], cwd=args.work.resolve(), env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
