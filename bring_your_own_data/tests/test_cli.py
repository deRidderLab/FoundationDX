import json
from pathlib import Path

import pytest

from foundationdx_byod import cli


def test_init_creates_relocatable_study(tmp_path):
    study = tmp_path / "study"
    assert cli.main(["init", str(study)]) == 0
    expected = {"config.json", "examples/expression.csv", "examples/outcomes.csv", "notebooks/BYOD_quickstart.ipynb"}
    assert {p.relative_to(study).as_posix() for p in study.rglob("*") if p.is_file()} == expected

    moved = study.rename(tmp_path / "renamed study")
    config = cli.load_config(moved / "config.json")
    assert Path(config["input"]["expression"]) == moved / "examples/expression.csv"
    assert Path(config["output"]["directory"]) == moved / "outputs"
    assert Path(config["model"]["asset_root"]) == cli.resource_root() / "assets"
    assert "asset_root" not in json.loads((moved / "config.json").read_bytes())["model"]


def test_init_refuses_existing_directory(tmp_path):
    study = tmp_path / "existing"
    study.mkdir()
    (study / "config.json").write_text("user config")
    with pytest.raises(SystemExit) as exc:
        cli.main(["init", str(study)])
    assert exc.value.code != 0
    assert list(study.iterdir()) == [study / "config.json"]
    assert (study / "config.json").read_text() == "user config"


def test_init_cleans_up_incomplete_study(tmp_path, monkeypatch):
    study = tmp_path / "interrupted"
    original_open = Path.open

    def fail_copy(path, *args, **kwargs):
        if path == study / "notebooks/BYOD_quickstart.ipynb":
            raise OSError("simulated write error")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_copy)
    with pytest.raises(OSError, match="simulated write error"):
        cli.init_study(study)
    assert not study.exists()
