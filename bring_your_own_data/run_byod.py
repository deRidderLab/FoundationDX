#!/usr/bin/env python3
"""Run BYOD directly from a FoundationDX source checkout."""

from pathlib import Path
import sys

from foundationdx_byod.cli import main as byod_main


def main() -> int:
    default_config = Path(__file__).with_name("config.json")
    return byod_main(["run", "--config", str(default_config), *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
