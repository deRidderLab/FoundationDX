#!/usr/bin/env python3
"""Plan, score, and collect the retained pathway and patient matching probes."""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "shared"))

from scoring.contract import PAPER_PROBES, PROBES, REGISTRIES, WORKSPACE, build_plan
from scoring.run import inspect, install_plan, score


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    actions = command.add_subparsers(dest="action", required=True)
    for name in ("check", "plan"):
        action = actions.add_parser(name, help="Validate inputs" if name == "check" else "Create a checked plan")
        action.add_argument("--study", choices=REGISTRIES, required=True)
        action.add_argument("--arm", action="append", default=[])
        action.add_argument("--step", action="append", type=int, default=[])
        action.add_argument("--probe", action="append", choices=PROBES,
                            help=f"Repeat to select specific probes. Defaults to {' and '.join(PAPER_PROBES)}.")
        action.add_argument("--input-root", type=Path, default=WORKSPACE,
                            help="Workspace directory mirroring the original paths for omitted prepared arrays")
        if name == "plan":
            action.add_argument("--output", type=Path, required=True)
    for name in ("score", "status", "collect"):
        action = actions.add_parser(name)
        action.add_argument("--output", type=Path, required=True)
        if name == "score":
            action.add_argument("--index", type=int, required=True, help="Zero-based checkpoint index in the plan")
            action.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    return command


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.action in ("check", "plan"):
            plan = build_plan(args.study, args.arm, args.step, args.probe, args.input_root)
            if args.action == "plan":
                install_plan(args.output, plan)
            result = dict(study=plan["study"], probes=plan["probes"], checkpoints=len(plan["checkpoints"]),
                          tasks=len(plan["checkpoints"]) * len(plan["probes"]))
        elif args.action == "score":
            result = score(args.output, args.index, args.device)
        else:
            result = inspect(args.output, collecting=args.action == "collect")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OSError, KeyError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
