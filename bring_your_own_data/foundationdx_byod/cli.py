"""Initialize a FoundationDX study or run its BYOD configuration."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from .api import load_config, preflight, run
from .resources import resource_root


def init_study(directory: Path) -> None:
    """Create a fresh study from the bundled example and notebook."""
    templates = resource_root()
    config = json.loads((templates / "config.json").read_bytes())
    config["model"].pop("asset_root", None)
    config["model"].pop("registry_path", None)
    files = {"config.json": (json.dumps(config, indent=2) + "\n").encode("utf-8")}
    for relative in (
        "examples/expression.csv",
        "examples/outcomes.csv",
        "notebooks/BYOD_quickstart.ipynb",
    ):
        files[relative] = (templates / relative).read_bytes()

    # Reserve the name exclusively, then roll back only the entries we created.
    with ExitStack() as cleanup:
        directory.mkdir(parents=True, exist_ok=False)
        cleanup.callback(directory.rmdir)
        for folder in ("examples", "notebooks"):
            subdirectory = directory / folder
            subdirectory.mkdir()
            cleanup.callback(subdirectory.rmdir)
        for relative, content in files.items():
            path = directory / relative
            with path.open("xb") as stream:
                cleanup.callback(path.unlink, missing_ok=True)
                stream.write(content)
        cleanup.pop_all()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="foundationdx-byod", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init_parser = commands.add_parser("init", help="Create a study with a config, example data and notebook.")
    init_parser.add_argument("directory", type=Path, help="New study directory")
    run_parser = commands.add_parser("run", help="Fit or score using a study configuration.")
    run_parser.add_argument("--config", type=Path, default=Path("config.json"), help="Study configuration file")
    run_parser.add_argument(
        "--preflight-only", action="store_true", help="Check assets, data and fold feasibility before training."
    )
    args = parser.parse_args(argv)

    if args.command == "init":
        try:
            init_study(args.directory)
        except FileExistsError:
            parser.exit(1, f"Study path already exists: {args.directory}\n")
        print(f"Created study in {args.directory}")
        return 0

    config = load_config(args.config)
    report = preflight(config)
    result = report if args.preflight_only else run(config, preflight_report=report)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0
