#!/usr/bin/env python3
"""Prepare one pooled, outcome-blind correction after the CPU gate."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import core, shared_combat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, choices=range(len(shared_combat.SCOPES)), required=True)
    args = parser.parse_args()
    core.require_slurm()
    core.verify_cpu_gate()
    marker = shared_combat.prepare_index(args.index)
    print(f'Authenticated pooled correction: {marker.relative_to(core.ROOT)}', flush=True)


if __name__ == '__main__':
    main()
