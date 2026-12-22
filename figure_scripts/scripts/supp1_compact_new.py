#!/usr/bin/env python3
"""Compare pathway scores and paired standardized patient and cancer gaps at 36,000 updates."""

import argparse
from pathlib import Path

from plot_inputs import MODE, figure_path
import supp1_compact as original
import supp1_new as standardized


def comparisons(data):
    """Use exactly the oriented comparisons from the original compact figure."""
    plot, _, axes, models, groups, gaps = data
    if original.STEP != plot.POSITIONS[-1]:
        raise ValueError("The compact comparison must use the final shared checkpoint")
    return original.comparisons(axes, models, groups, gaps=gaps)


def draw(plt, rows, _page):
    return original.draw(plt, rows, standardized=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=figure_path("supp1_compact_new"))
    output = parser.parse_args().output.resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF path")
    rows = comparisons(standardized.inputs())
    if MODE != "prepare":
        standardized.render(output, rows, draw, "FoundationDX pretraining choices and standardized gaps",
                            [("Representative comparisons", None)])


if __name__ == "__main__":
    main()
