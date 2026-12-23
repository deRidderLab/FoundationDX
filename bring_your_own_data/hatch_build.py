"""Include the paper's verified inference assets and writable-study templates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


RESOURCE_PREFIX = "foundationdx_byod/_resources/"
RESOURCES = (
    "CITATION.md",
    "REDISTRIBUTION_NOTICE.md",
    "assets/mappings/README.md",
    "assets/mappings/ensembl_to_symbol.provenance.json",
    "assets/model_registry.json",
    "assets/release.json",
    "config.json",
    "examples/expression.csv",
    "examples/outcomes.csv",
    "notebooks/BYOD_quickstart.ipynb",
    "schemas/config.schema.json",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class PaperAssetsHook(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        # A standalone source export carries the same agreement as the repository.
        agreement = root.parent / "LICENSE.md"
        if agreement.is_file() and sha256(root / "LICENSE.md") != sha256(agreement):
            raise ValueError("The package LICENSE.md differs from the repository EULA")
        release = json.loads((root / "assets/release.json").read_bytes())
        members = release["inference"]["members"]
        if (release["epoch"], release["step"], len(members)) != (775, 558000, 13):
            raise ValueError("Expected the paper's 13 epoch-775 inference files")
        model_root = root / "assets/models" / release["model"]
        resources = list(RESOURCES)
        for name, expected in members.items():
            path = model_root / name
            if not path.resolve().is_relative_to(model_root.resolve()) or sha256(path) != expected:
                raise ValueError(f"Incorrect inference asset: {name}")
            resources.append(path.relative_to(root).as_posix())

        prefix = RESOURCE_PREFIX if self.target_name == "wheel" else ""
        for name in resources:
            source = root / name
            if not source.is_file() or source.resolve() != source:
                raise ValueError(f"Missing or linked package resource: {name}")
            build_data["force_include"][str(source)] = prefix + name

    def finalize(self, version, build_data, artifact_path):
        if self.target_name != "wheel" or version != "standard":
            return

        sources = {name: Path(source) for source, name in self.build_config.only_include.items()}
        sources.update({name: Path(source) for source, name in build_data["force_include"].items()})
        with ZipFile(artifact_path) as wheel:
            files = wheel.namelist()
            metadata = f"{Path(artifact_path).name.split('-')[0]}-{self.metadata.version}.dist-info/"
            sources[metadata + "licenses/LICENSE.md"] = Path(self.root) / "LICENSE.md"
            expected = set(sources) | {metadata + name for name in ("METADATA", "WHEEL", "entry_points.txt", "RECORD")}
            if len(files) != len(expected) or set(files) != expected:
                raise ValueError(f"Unexpected wheel inventory: {sorted(set(files) ^ expected)}")
            for name, source in sources.items():
                with wheel.open(name) as stream:
                    built = hashlib.file_digest(stream, "sha256").hexdigest()
                if built != sha256(source):
                    raise ValueError(f"Wheel and checkout differ: {name}")
