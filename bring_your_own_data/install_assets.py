"""Verify the bundled epoch-775 files or install the optional Ensembl mapping."""
import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_tree(directory, expected):
    for name, digest in expected.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Incorrect or missing M1000 inference asset: {name}")


def install(archive, assets):
    lock = json.loads((ROOT / "assets/release.json").read_bytes())
    expected = lock["inference"]
    if archive.stat().st_size != expected["size_bytes"] or sha256(archive) != expected["sha256"]:
        raise ValueError("Inference archive size or SHA-256 differs from the paper release")
    directory = assets / "models" / lock["model"]
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        verify_tree(directory, expected["members"])
        return directory
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp) / "model"
        staged.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.namelist()
            if sorted(members) != sorted(expected["members"]):
                raise ValueError("Unexpected inference archive inventory")
            for name in members:
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(name) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
        verify_tree(staged, expected["members"])
        try:
            staged.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            verify_tree(directory, expected["members"])
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", help="Optional matching inference ZIP or HTTPS URL for a separate installation")
    parser.add_argument("--mapping", type=Path, help="Optional authorized ensembl_to_symbol.csv for Ensembl inputs")
    args = parser.parse_args()
    assets = ROOT / "assets"
    with tempfile.TemporaryDirectory(dir=assets) as tmp:
        if args.archive:
            if urlparse(args.archive).scheme == "https":
                archive = Path(tmp) / "download.zip"
                with urllib.request.urlopen(args.archive, timeout=60) as source, archive.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
            else:
                archive = Path(args.archive)
            directory = install(archive, assets)
        else:
            lock = json.loads((assets / "release.json").read_bytes())
            directory = assets / "models" / lock["model"]
            verify_tree(directory, lock["inference"]["members"])
        if args.mapping:
            source = Path(tmp) / "mapping.csv"
            shutil.copyfile(args.mapping, source)
            provenance = assets / "mappings/ensembl_to_symbol.provenance.json"
            if sha256(source) != json.loads(provenance.read_bytes())["compact_mapping_sha256"]:
                raise ValueError("Ensembl mapping differs from the recorded paper mapping")
            source.replace(assets / "mappings/ensembl_to_symbol.csv")
    print(f"Verified epoch-775 inference assets at {directory}")


if __name__ == "__main__":
    main()
