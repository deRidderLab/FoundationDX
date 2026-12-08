"""Save numeric Matplotlib layers and check their scientific values against frozen measurements."""
from __future__ import annotations

import importlib
import json

import numpy as np

STUDY = "fdx_m1000_576k_study"
AXIS = "fdx_axis_study"


def capture(fig, arrays, metadata):
    """Describe each artist in data or path coordinates, including bounds, labels and units."""
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    from matplotlib.patches import Rectangle

    for index, ax in enumerate(fig.axes):
        groups = {}
        def put(label, array):
            a = np.ma.asarray(array, dtype=float)
            if a.size:
                key = f"axis{index}_{label}"
                arrays[key] = a.filled(np.nan)
                groups[key] = list(a.shape)
        for j, line in enumerate(ax.lines):
            put(f"line{j}_xy", line.get_xydata())
        for j, image in enumerate(ax.images):
            put(f"image{j}", image.get_array())
        for j, collection in enumerate(ax.collections):
            if isinstance(collection, PathCollection):
                put(f"scatter{j}_xy", collection.get_offsets())
            elif isinstance(collection, (LineCollection, PolyCollection)):
                paths = [p.vertices for p in collection.get_paths() if p.vertices.size]
                if paths:
                    put(f"collection{j}_vertices", np.concatenate(paths))
                    put(f"collection{j}_path_lengths", [len(p) for p in paths])
        for j, rectangle in enumerate(ax.patches):
            if isinstance(rectangle, Rectangle):
                put(f"rectangle{j}_xywh", rectangle.get_bbox().bounds)
        metadata.append({"axis": index,
                         "title": ax.get_title(loc="left") or ax.get_title() or ax.get_title(loc="right"),
                         "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
                         "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
                         "xlim": list(ax.get_xlim()), "ylim": list(ax.get_ylim()),
                         "x_ticklabels": [t.get_text() for t in ax.get_xticklabels()],
                         "y_ticklabels": [t.get_text() for t in ax.get_yticklabels()],
                         "annotations": [t.get_text() for t in ax.texts],
                         "figure_notes": [t.get_text() for t in fig.texts] if not index else [],
                         "arrays": groups})


def matching_line(ax, x, y):
    for line in ax.lines:
        actual = line.get_xydata()
        if actual.shape == (len(x), 2) and np.allclose(actual, np.column_stack((x, y)),
                                                        rtol=1e-10, atol=1e-12, equal_nan=True):
            return
    raise ValueError(f"No rendered series matches {ax.get_title(loc='left')} ({len(x)} points)")


def raw_pathways(folders, selected=None):
    arrays = []
    for folder in folders:
        with np.load(folder / "pathway.npz") as data:
            keys = [(lib, name.rsplit(":", 1)[-1] if lib == "Reactome" else name)
                    for lib, name in zip(data["collections"], data["pathway_names"], strict=True)]
            keep = [keys.index(k) for k in selected] if selected is not None else [
                i for i, (lib, _) in enumerate(keys) if lib == "Reactome"]
            arrays.append((data["hits"][:, keep] - data["chance"][:, keep]) / data["counts"][:, keep])
    return np.stack(arrays)


def verify_cancer_pathways(name, root, folders, fig):
    mod = importlib.import_module(STUDY + ".plot_cancer_pathway_gains")
    cohort = json.loads((root / AXIS / "prepared/patients.json").read_text())
    idx = np.load(root / AXIS / "prepared/pan_cancer_indices.npy")
    labels = np.array([cohort[i]["cancer"] for i in idx])
    values = raw_pathways(folders, mod.KEYS)
    if len(set(cohort[i]["patient"] for i in idx)) != 1056 or any(sum(labels == c) != 32 for c in mod.CANCERS):
        raise ValueError("Unbalanced pan-cancer cohort")
    if name in ("cancer_pathway_gain_heatmap", "cancer_pathway_checkpoint_and_gain"):
        def relative(matrix):
            return np.stack([matrix[labels == c].mean(0) - matrix[labels != c].mean(0) for c in mod.CANCERS]).T
        targets = [relative(values[1] - values[0])]
        if name == "cancer_pathway_checkpoint_and_gain":
            targets.insert(0, relative(values[1]))
        blocks = [np.asarray(im.get_array()) for ax in fig.axes for im in ax.images]
        np.testing.assert_allclose(np.concatenate(blocks), np.concatenate(targets), rtol=1e-9, atol=1e-10)
    else:
        centered = "kich_kirc" in name
        examples = (mod.KICH_EXAMPLE, mod.KIRC_EXAMPLE) if centered else mod.EXAMPLES
        for ax, (cancer, key, *_) in zip(fig.axes, examples, strict=True):
            selected = values[:, :, mod.KEYS.index(key)]
            group = selected[:, labels == cancer]
            background = selected[:, labels != cancer].mean(1)
            if centered:
                group = group - background[:, None]
            np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 1], group.ravel(), atol=1e-10)
            matching_line(ax, [0, 1], group.mean(1))
            if not centered:
                matching_line(ax, [0, 1], background)
