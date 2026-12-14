#!/usr/bin/env python3
"""Plot the M1000 bilinear mutation benchmark against raw-expression logistic regression."""

from importlib import import_module


METHODS = {"bilinear": ("Bilinear", "#1f77b4", "o")}
TITLE = "b   M1000 128D"
Y_TICK = 0.025


if __name__ == "__main__":
    import_module("1c").run_panel("2b", methods=METHODS, title=TITLE, y_tick=Y_TICK, caption=None)
