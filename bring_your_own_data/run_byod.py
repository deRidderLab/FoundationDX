#!/usr/bin/env python3
"""Command-line entry point for FoundationDX BYOD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundationdx_byod import load_config, preflight, run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--preflight-only", action="store_true", help="Validate assets/data and report estimates without training.")
    args = parser.parse_args()

    config = load_config(args.config)
    report = preflight(config)
    if args.preflight_only:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    summary = run(config, preflight_report=report)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
