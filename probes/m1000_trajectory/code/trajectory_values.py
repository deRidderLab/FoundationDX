"""Save numeric Matplotlib layers and check their scientific values against frozen measurements."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np

STUDY = "fdx_m1000_576k_study"
EARLY = "fdx_m1000_72k_study"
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


def verify_geometry(name, study, fig, folders):
    with np.load(study / "exports/pathway_geometry.npz") as data:
        if name == "pathway_similarity_heatmaps":
            first, best = data["similarities"]
            delta = best - first
            np.fill_diagonal(delta, np.nan)
            for ax, expected in zip(fig.axes, (first, best, delta), strict=True):
                np.testing.assert_allclose(ax.images[0].get_array().filled(np.nan), expected, equal_nan=True)
        elif name == "pathway_stat1_neighbors":
            keep = data["anchor_genes"] != "STAT1"
            values = data["anchor_similarity"][:, keep]
            members = data["anchor_members"][keep]
            ranks = np.argsort(np.argsort(-values, kind="stable", axis=1), axis=1) + 1
            for collection, mask in zip(fig.axes[0].collections[:2], (~members, members), strict=True):
                np.testing.assert_array_equal(collection.get_offsets(), ranks[:, mask].T)
        else:
            scores = raw_pathways(folders).mean(axis=1)
            np.testing.assert_allclose(fig.axes[2].collections[0].get_offsets(), scores.T, rtol=1e-9, atol=1e-10)
            for ax, scores in zip(fig.axes[:2], data["similarities"], strict=True):
                if sum(len(item.get_offsets()) for item in ax.collections) != len(scores):
                    raise ValueError("Gene map dropped a gene")


def verify_retrieval(name, study, fig):
    original = json.loads((study / "exports/paper_biology/probe1_retrieval_summary.json").read_text())
    cutoffs = np.array(original["cutoffs"])
    if original["tumors_reencoded"] != 264:
        raise ValueError("Unexpected retrieval cohort")
    for i, library in enumerate(("Reactome", "KEGG")):
        values = original["libraries"][library]
        rates = np.array(values["rates"])
        if name.startswith("partner_"):
            for curve in rates[:, 0]:
                matching_line(fig.axes[i], cutoffs, curve)
        else:
            for pair in rates:
                for curve in pair:
                    matching_line(fig.axes[2 * i], cutoffs, curve)
            for advantage in np.array(values["partner_advantage"]):
                matching_line(fig.axes[2 * i + 1], cutoffs, 100 * advantage)


def validate_and_compare(name, root, fig):
    study = root / STUDY
    best = json.loads((study / "exports/results.json").read_text())["training"]["best_step"]
    if best != 558000:
        raise ValueError("Unexpected selected model")
    folders = [root / EARLY / "probes/M1000_128d/step_000000/p12",
               study / f"probes/M1000_128d/step_{best:06d}/p12"]
    if name.startswith("cancer_pathway"):
        verify_cancer_pathways(name, root, folders, fig)
    elif name.startswith("pathway_"):
        verify_geometry(name, study, fig, folders)
    elif name == "learned_biology_reactome":
        mod = importlib.import_module(STUDY + ".plot_learned_biology")
        scores = raw_pathways(folders, [("Reactome", accession) for accession in mod.PATHWAYS])
        for values in scores:
            matching_line(fig.axes[0], values.mean(0), np.arange(values.shape[1])[::-1])
    else:
        verify_retrieval(name, study, fig)
