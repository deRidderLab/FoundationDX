"""Build or restore the versioned, locally prepared study downloads."""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path(__file__).with_name("study_assets.json")
DEFAULT = ROOT / "release_assets/zenodo"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(relative):
    with (ROOT / relative).open(newline="") as stream:
        return list(csv.DictReader(stream))


def members():
    packs = {}
    for name, registry, expected in (
        ("axis-single-slot-checkpoints", "pretraining_comparisons/checkpoints/registry.csv", 84),
        ("m1000-trajectory-checkpoints", "probes/m1000_trajectory/checkpoints/registry.csv", 10),
    ):
        rows = [r for r in read_rows(registry) if r["weights"] == "installed"]
        if len(rows) != expected or len({r["checkpoint_path"] for r in rows}) != expected:
            raise ValueError(f"Unexpected checkpoint coverage in {registry}")
        files = {}
        for row in rows:
            files[row["checkpoint_path"]] = row["checkpoint_sha256"]
            files[row["checkpoint_receipt_path"]] = None
        packs[name] = files
    # The active numerical sources used by the nine-page comparison. All are aggregate tables or configs.
    keys = {
        "fdx_axis_study/extended_probes/figures_pan_cancer_recovery_energy/index.json",
        "fdx_axis_study/extended_probes/exports/probe1_summary.csv",
        "fdx_axis_study/extended_probes/exports/probe2_summary.csv",
        "fdx_axis_study/extended_probes/pan_cancer_energy_gaps/summary.csv",
        "fdx_m1000_72k_study/study.json", "fdx_m1000_72k_study/config/M1000_64d.json",
        "fdx_m1000_72k_study/config/M1000_128d.json", "fdx_m1000_72k_study/exports/probe_metrics.csv",
        "fdx_m1000_576k_study/exports/probe2_between_metrics.csv",
    }
    sources = {r["source"]: r for r in read_rows("probes/provenance/files.csv")}
    packs["probe-aggregate-sources"] = {sources[k]["path"]:sources[k]["sha256"] for k in keys}
    old = "Pretraining/M1000_128D_epoch0_reconstructed"
    provenance = json.loads((ROOT / old / "provenance.json").read_text())
    base = "Pretraining/M1000_128D_best_validation_step_558000"
    canonical = json.loads((ROOT / base / "EXPORT_MANIFEST.json").read_text())
    support = {f"{base}/{k}":v for k,v in canonical["files"].items() if not k.endswith(".pt")}
    support[provenance["checkpoint"]["path"]] = provenance["checkpoint"]["sha256"]
    support[f"{base}/EXPORT_MANIFEST.json"] = None
    packs["pretraining-support"] = support
    return packs


def checked_path(relative, root):
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts or not name.parts or name.parts[0] == ".git":
        raise ValueError(f"Unsafe release member {relative}")
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or any(p.is_symlink() for p in (path, *path.parents) if p != root and root in p.parents):
        raise ValueError(f"Unexpected symlink in {relative}")
    return path


def member_records(files):
    records = {}
    for rel, expected in sorted(files.items()):
        path = checked_path(rel, ROOT)
        records[rel] = {"bytes": path.stat().st_size, "sha256": expected or digest(path)}
    return records


def transfer(src, dest=None):
    checksum = hashlib.sha256()
    while data := src.read(1024 * 1024):
        checksum.update(data)
        if dest is not None:
            dest.write(data)
    return checksum.hexdigest()


def archive_member(path):
    """Keep the original ZIP layout and checksums when building or reading study bundles."""
    for current, original in (
        ("pretraining_comparisons/checkpoints/", "axis_study/checkpoints/"),
        ("probes/pretraining_comparisons/", "probes/axis_models/"),
    ):
        if path.startswith(current):
            return original + path[len(current):]
    return path


def validate_layout(archive, entries):
    names = archive.namelist()
    if sorted(names) != sorted(map(archive_member, entries)):
        raise ValueError("Unexpected ZIP inventory")
    for rel, record in entries.items():
        if archive.getinfo(archive_member(rel)).file_size != record["bytes"]:
            raise ValueError(f"Wrong size: {rel}")


def validate_members(bundle, entries):
    with zipfile.ZipFile(bundle) as archive:
        validate_layout(archive, entries)
        for rel, record in entries.items():
            with archive.open(archive_member(rel)) as stream:
                if transfer(stream) != record["sha256"]:
                    raise ValueError(f"Content mismatch: {rel}")


def write_bundle(path, entries):
    with zipfile.ZipFile(path, "x", allowZip64=True) as archive:
        for rel in sorted(entries, key=archive_member):
            expected = entries[rel]
            header = zipfile.ZipInfo(archive_member(rel))
            header.create_system = 3
            header.external_attr = 0o100644 << 16
            source = checked_path(rel, ROOT)
            with archive.open(header, "w", force_zip64=True) as out, source.open("rb") as src:
                if transfer(src, out) != expected["sha256"]:
                    raise ValueError(f"Study checksum mismatch: {rel}")


def place(path, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        dest.hardlink_to(path)
    except FileExistsError:
        if dest.is_symlink() or digest(dest) != expected:
            raise ValueError(f"Conflicting destination: {dest}")


def build_one(name, files, folder, reuse):
    filename = name + ".zip"
    entries = member_records(files)
    target = folder / filename
    lock = json.loads(LOCK.read_bytes()) if LOCK.exists() else {}
    saved = lock.get(filename)
    if saved and saved["members"] != entries:
        raise ValueError(f"Source inventory differs from the paper release: {name}")
    if target.exists() and saved:
        if target.stat().st_size != saved["bytes"] or digest(target) != saved["sha256"]:
            raise ValueError(f"Published archive differs from the lock: {name}")
        print(f"Verified existing {filename}", flush=True)
        return
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        if target.exists():
            candidate = target
            validate_members(candidate, entries)
        elif reuse and (reuse / filename).is_file():
            candidate = reuse / filename
            validate_members(candidate, entries)
        else:
            candidate = Path(temp) / filename
            write_bundle(candidate, entries)
        rec = {"bytes": candidate.stat().st_size, "sha256": digest(candidate), "members": entries}
        if saved and saved != rec:
            raise ValueError(f"Archive differs from the release checksum: {name}")
        if candidate != target:
            place(candidate, target, rec["sha256"])
    # The lock is cumulative, so interrupted runs can resume at the next bundle.
    with (folder / ".study_assets.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        lock = json.loads(LOCK.read_bytes()) if LOCK.exists() else {}
        if filename in lock and lock[filename] != rec:
            raise ValueError(f"Release lock conflict: {name}")
        lock[filename] = rec
        with tempfile.NamedTemporaryFile("w", dir=LOCK.parent, delete=False) as out:
            json.dump(lock, out, sort_keys=True, indent=2)
            out.write("\n")
        Path(out.name).chmod(0o644)
        Path(out.name).replace(LOCK)
    print(f"Locked {filename}: {rec['bytes']} bytes, {len(entries)} members", flush=True)


def restore(bundle, destination, verify_only=False):
    locked = json.loads(LOCK.read_bytes()).get(bundle.name)
    if not locked or bundle.stat().st_size != locked["bytes"] or digest(bundle) != locked["sha256"]:
        raise ValueError(f"Unrecognized or changed study download: {bundle.name}")
    files = locked["members"]
    if verify_only:
        validate_members(bundle, files)
    else:
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle) as archive, tempfile.TemporaryDirectory(dir=destination) as temp:
            validate_layout(archive, files)
            staged = []
            for rel, record in files.items():
                dest = checked_path(rel, destination)
                if dest.exists():
                    if digest(dest) != record["sha256"]:
                        raise ValueError(f"Existing file differs: {dest}")
                    continue
                stage = Path(temp) / rel
                stage.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(archive_member(rel)) as src, stage.open("xb") as out:
                    if transfer(src, out) != record["sha256"]:
                        raise ValueError(f"Content mismatch: {rel}")
                staged.append((stage, dest, record["sha256"]))
            for stage, dest, expected in staged:
                place(stage, dest, expected)
    print(f"{bundle.name}: {len(files)} verified members", flush=True)


def restore_pretraining(folder, destination):
    """Assemble and verify the complete original 558k export and epoch-zero comparator."""
    model_release = json.loads((ROOT / "bring_your_own_data/assets/release.json").read_bytes())
    base = Path("Pretraining/M1000_128D_best_validation_step_558000")
    inference, training = model_release["inference"], model_release["training"]
    archive = folder / inference["filename"]
    original = folder / training["filename"]
    for path, lock in ((archive, inference), (original, training)):
        if path.stat().st_size != lock["size_bytes"] or digest(path) != lock["sha256"]:
            raise ValueError(f"Invalid model download: {path.name}")
    restore(folder / "pretraining-support.zip", destination)
    checkpoint = "checkpoints/M1000_128D_step_558000.pt"
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=destination) as temp:
        extracted = Path(temp) / "inference.pt"
        expected = inference["members"][checkpoint]
        with z.open(checkpoint) as src, extracted.open("xb") as out:
            if transfer(src, out) != expected:
                raise ValueError(f"Inference checkpoint differs: {checkpoint}")
        place(extracted, checked_path(str(base / checkpoint), destination), expected)
        # Keep the canonical training state independent of the downloaded file.
        staged = Path(temp) / "training.pt"
        shutil.copyfile(original, staged)
        if digest(staged) != training["sha256"]:
            raise ValueError("Changed epoch-775 training download")
        place(staged, checked_path(str(base / "training/checkpoints/step_558000.pt"), destination), training["sha256"])
    original_manifest = json.loads((destination / base / "EXPORT_MANIFEST.json").read_bytes())
    for name, expected in original_manifest["files"].items():
        if digest(checked_path(str(base / name), destination)) != expected:
            raise ValueError(f"Canonical pretraining member differs: {name}")
    print(f"Verified {len(original_manifest['files'])} original export files and epoch-zero comparator.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    make = subs.add_parser("build")
    make.add_argument("--output", type=Path, default=DEFAULT)
    make.add_argument("--only", metavar="NAME", help="Build one named study bundle and record its checksum")
    make.add_argument("--reuse-from", type=Path, help="Reuse complete ZIPs after checking each member against local sources")
    for action in ("restore", "verify"):
        command = subs.add_parser(action)
        command.add_argument("bundle", type=Path)
        command.add_argument("--destination", type=Path, default=ROOT)
    command = subs.add_parser("restore-pretraining", help="Assemble the original epoch-775 portable pretraining export")
    command.add_argument("--assets-dir", type=Path, default=DEFAULT)
    command.add_argument("--destination", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == "build":
        packs = members()
        if args.only and args.only not in packs:
            parser.error("--only must be one of " + ", ".join(sorted(packs)))
        args.output.mkdir(parents=True, exist_ok=True)
        for name in ([args.only] if args.only else packs):
            build_one(name, packs[name], args.output, args.reuse_from)
    elif args.action == "restore-pretraining":
        restore_pretraining(args.assets_dir, args.destination.resolve())
    else:
        restore(args.bundle, args.destination.resolve(), args.action == "verify")


if __name__ == "__main__":
    main()
