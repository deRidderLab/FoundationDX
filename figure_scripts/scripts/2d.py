#!/usr/bin/env python3
"""Plot the FoundationDX mutation benchmark against raw-expression logistic regression."""

from importlib import import_module


METHODS = {"bilinear": ("FoundationDX", "#593B5E", "o")}
TITLE = "D   Mutation prediction with the bilinear head"
Y_TICK = 0.025


if __name__ == "__main__":
    import_module("2a").run_panel("2d", table_id="2b", methods=METHODS, title=TITLE, y_tick=Y_TICK, caption=None)
