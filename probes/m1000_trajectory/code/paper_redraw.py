"""Redraw the registered 128D M1000 figures from installed probe measurements."""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

TRAJECTORY = Path(__file__).resolve().parents[1]
PROBES = TRAJECTORY.parent
STUDY = "fdx_m1000_576k_study"
EARLY = "fdx_m1000_72k_study"
PREVIOUS = "fdx_m1000_288k_study"
sys.path.insert(0, str(PROBES / "shared"))

from replay import PaperSource

def manifest():
    return json.loads((PROBES / "provenance/EXPORT_MANIFEST.json").read_text())


def required_members(figures):
    """Raw inputs for Figure 1g and Supplementary Figure 2, using the installed methods."""
    return sorted({name for figure in figures for name in figure["saved_inputs"]})


@contextmanager
def trajectory_summary(root):
    """The 576k plot target rebinds the unchanged 288k plotting function to its own output dirs."""
    import numpy as np
    # The original plotting modules import training setup via .common. Provide the four
    # globals they use when plotting saved results, keeping their actual figure functions.
    aliases = {}
    report = root / "reports/fdx_m1000_576k_2026-11-09"
    report.mkdir(parents=True, exist_ok=True)
    for project in (EARLY, PREVIOUS):
        module = types.ModuleType(project + ".common")
        module.ROOT, module.REPORT, module.os, module.np = root / STUDY, report, os, np
        aliases[module.__name__] = module
    with patch.dict(sys.modules, aliases):
        yield importlib.import_module(PREVIOUS + ".plots").probe_figure

