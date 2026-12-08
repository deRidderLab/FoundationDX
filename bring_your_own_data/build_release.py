"""Rebuild the two paper model artifacts from the canonical pretraining export."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "m1000_128d_best_validation_step558000"
ARCHIVE = "m1000-epoch775-inference.zip"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(record):
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


def assemble(source, staging):
    registry = json.loads((ROOT / "assets/model_registry.json").read_bytes())
    entry = registry["models"][MODEL]
    original = json.loads((source / "EXPORT_MANIFEST.json").read_bytes())
    fields = ("checkpoint", "model_config", "gene_order", "preprocessing", "reference",
              "selection_metadata", "validation_history")
    names = {entry[k]: entry[k + "_sha256"] for k in fields}
    names.update({item["path"]: item["sha256"] for item in entry["source_files"]})
    files = {Path(path).relative_to(Path("models") / MODEL).as_posix(): digest for path, digest in names.items()}
    manifest = {"model_id": "M1000_128d", "step": 558000, "files": files,
                "selection": original["selection"], "source_checkpoint_sha256": original["source_checkpoint_sha256"]}
    for name, digest in files.items():
        if original["files"][name] != digest or sha256(source / name) != digest:
            raise ValueError(f"Canonical asset checksum mismatch: {name}")
    manifest_bytes = json_bytes(manifest)
    if hashlib.sha256(manifest_bytes).hexdigest() != entry["export_manifest_sha256"]:
        raise ValueError("Inference manifest differs from the paper registry")
    archive = staging / ARCHIVE
    with zipfile.ZipFile(archive, "w") as bundle:
        for name in sorted([*files, "EXPORT_MANIFEST.json"]):
            member = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            data = manifest_bytes if name == "EXPORT_MANIFEST.json" else (source / name).read_bytes()
            bundle.writestr(member, data)
    return archive


def install_copy(source, destination, expected):
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        if sha256(destination) != expected:
            raise ValueError(f"A different file occupies {destination}")
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        shutil.copyfile(source, staged)
        if sha256(staged) != expected:
            raise ValueError(f"Asset checksum mismatch: {source}")
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "Pretraining/M1000_128D_best_validation_step_558000")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "release_assets")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    lock = json.loads((ROOT / "assets/release.json").read_bytes())
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        archive = assemble(args.source, Path(tmp))
        for service in ("github", "zenodo"):
            install_copy(archive, args.output / service / ARCHIVE, lock["inference"]["sha256"])
    training = lock["training"]
    install_copy(args.source / "training/checkpoints/step_558000.pt", args.output / "zenodo" / training["filename"], training["sha256"])
    print("Verified both inference mirrors and the independent training checkpoint.")


if __name__ == "__main__":
    main()
