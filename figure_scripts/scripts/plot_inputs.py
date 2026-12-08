"""Interchange between the authorized calculation and the standalone figure redraw."""

import json
import os
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[1]
MODE = os.getenv("M1000_FIGURE_MODE", "source")
DATA = Path(os.getenv("M1000_FIGURE_DATA", FIGURES / "plot_data"))


def plot_input(panel, prepare):
    """Read or calculate the exact arguments used for drawing this panel."""
    path = DATA / f"{panel}.json"
    if MODE == "redraw":
        return json.loads(path.read_text(encoding="utf-8"))
    data = prepare()
    if MODE == "prepare":
        path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                        encoding="utf-8")
        raise SystemExit(0)
    return data


def figure_path(panel):
    return Path(os.getenv("M1000_FIGURE_OUTPUT", FIGURES / "figures")) / f"{panel}.pdf"
