"""Look up exported sources and stage disposable, verified inputs for figure redraws."""
import csv
import hashlib
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PaperSource:
    def __init__(self):
        self.home = Path(__file__).resolve().parents[2]
        self.provenance = self.home / "probes" / "provenance"
        with (self.provenance / "files.csv").open(newline="") as stream:
            self.files = {row["source"]: row for row in csv.DictReader(stream)}

    def resolve(self, original):
        key = str(original)
        if key not in self.files:
            raise KeyError(f"Unregistered or unexported source: {original}")
        path = self.home / self.files[key]["path"]
        if not path.resolve().is_relative_to(self.home):
            raise ValueError(f"Source leaves the repository: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Authorized figure input required at {path}")
        return path

    @contextmanager
    def stage(self, output, members):
        output = Path(output).resolve()
        protected = [self.home / name for name in ("Pretraining", "probes", "pretraining_comparisons")]
        if any(output == p or p in output.parents for p in protected):
            raise ValueError("Choose a redraw output outside the installed source directories")
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".paper-source-", dir=output) as tmp:
            root = Path(tmp)
            for original in sorted(set(map(str, members))):
                rel = PurePosixPath(original)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Invalid staged path: {original}")
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.resolve(original), dest)
                if sha256(dest) != self.files[original]["sha256"]:
                    raise ValueError(f"Changed paper input: {original}")
            yield root
