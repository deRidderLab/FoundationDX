#!/usr/bin/env python3
"""Plot the gain in pathway neighborhoods across 33 cancers."""

from importlib import import_module


SOURCE = "cancer_pathway_gain_heatmap"


def draw_panel(probe, data):
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm
    import numpy as np

    if tuple(data["cancers"]) != probe.CANCERS or tuple(map(tuple, data["keys"])) != probe.KEYS:
        raise ValueError("Unexpected cancer or pathway ordering for the heatmap")
    contrast = np.asarray(data["contrast"])
    fig = plt.figure(figsize=(13.7, 5.55))
    grid = fig.add_gridspec(
        2, 1, left=.218, right=.979, bottom=.235, top=.775,
        hspace=.21, height_ratios=[len(group) for group in probe.PATHWAYS.values()],
    )
    fig.text(.045, .937, "Pathway neighborhood gains across cancers", fontsize=17, weight="bold")
    limit = np.ceil(np.abs(contrast).max() * 10) / 10
    norm = AsinhNorm(linear_width=.12, vmin=-limit, vmax=limit)
    image = probe.draw_heatmap_blocks(fig, grid, contrast, norm, (probe.KICH_EXAMPLE[:2],), show_cancers=True)
    probe.draw_colorbar(fig, image, [.34, .112, .435, .026], "Difference in gain (excess same-pathway neighbors)")
    return fig


if __name__ == "__main__":
    import_module("3c").run_pathway_panel("supp2", SOURCE, __doc__)
