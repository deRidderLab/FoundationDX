"""Resolve the originals of retired or replaced files in the probe export."""

import csv
import hashlib
from pathlib import Path, PurePosixPath


LEDGER = "probes/provenance/cms_archive.csv"
ORIGINALS = "archive/cms_probe/originals"


class ArchivedFiles:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.originals = self.root / ORIGINALS
        self.files = {}
        ledger = self.root / LEDGER
        if not ledger.is_file():
            return
        with ledger.open(newline="", encoding="utf-8") as stream:
            for entry in csv.DictReader(stream):
                relative = self.relative(entry["path"]).as_posix()
                if relative in self.files:
                    raise ValueError(f"Duplicate archived probe file: {relative}")
                self.files[relative] = entry

    @staticmethod
    def relative(name):
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] in ("archive", ".git"):
            raise ValueError(f"Invalid original probe path: {name}")
        return relative

    def resolve(self, name, expected=None):
        relative = self.relative(name)
        entry = self.files.get(relative.as_posix())
        if entry is None:
            base = self.root
        else:
            if expected is not None and entry["sha256"] != expected:
                raise ValueError(f"Archived file identity differs for {relative}")
            base = self.originals
        path = base / relative
        if not path.resolve().is_relative_to(base):
            raise ValueError(f"Original probe path escapes its directory: {path}")
        return path

    def verify(self):
        if not self.files:
            raise ValueError(f"Archive inventory is missing or empty: {self.root / LEDGER}")
        for name, record in self.files.items():
            path = self.resolve(name)
            if not path.is_file() or path.stat().st_size != int(record["bytes"]):
                raise ValueError(f"Archived original is missing or truncated: {name}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError(f"Archived original checksum differs: {name}")
        return len(self.files)
