#!/usr/bin/env python3
"""Compare pathway retrieval and patient matching for the compact version of Fig. S1."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import io
from itertools import groupby
import json
import os
from pathlib import Path
import tempfile

from plot_inputs import DATA, MODE, figure_path
from supp1 import comparison_module


STEP = 36_000
ORDERING = "supp1_compact_ordering.csv"
CENTROID = "centroid_alignment"
NATIVE = "native_energy"
N_CANCERS, PER_CANCER = 33, 32
N_PATIENTS = N_CANCERS * PER_CANCER
WIDTH, HEIGHT = (mm * 72 / 25.4 for mm in (297, 210))
INK, MUTED, RULE = "#18324D", "#485F72", "#CCD7E0"
PLUM, LAVENDER = "#593B5E", "#EAE2F0"
TEAL, ORANGE = "#137E74", "#C66A38"

# Only the varying setting must match the adopted encoder. The other settings
# are held fixed within a pair and can differ between pairs on the same axis.
CHOICES = {
    "loss": ("Pretraining\nobjective", ("loss",)),
    "view_size": ("Genes per view", ("context_genes", "target_genes")),
    "view_geometry": ("View\nconfiguration", ("context_genes", "target_genes")),
    "overlap": ("Context–target\noverlap", ("overlap",)),
    "target_count": ("Target views", ("target_views",)),
    "encoder_count": ("Encoder weights", ("encoders",)),
    "alignment_recipe": ("JEPA alignment", ("alignment",)),
    "decoder": ("Reconstruction\ndecoder", ("decoder",)),
    "embedding_width": ("Embedding size", ("embedding_dim",)),
}
# Choose representative pairs by design, independently of the scores.
REPRESENTATIVES = {
    "loss": ("B", "R"),
    "view_geometry": ("M1000", "S70D"),
    "target_count": ("M1000", "B"),
    "encoder_count": ("P70-8", "D70-8"),
    "alignment_recipe": ("M70", "P70-8"),
}


@dataclass(frozen=True)
class Comparison:
    setting: str
    alternative: str
    background: str
    differences: tuple[float, ...]
    representative: bool
    energy: str | None


def geometry(m):
    return f'{int(m["context_genes"]):,} / {int(m["target_genes"]):,}'


def setting(axis, m):
    if axis == "loss":
        return {"combined": "Combined", "expression": "Reconstruction only", "jepa": "JEPA only"}[m["loss"]]
    if axis == "view_size":
        if m["context_genes"] != m["target_genes"]:
            raise ValueError("The view-size comparison requires equal-sized views")
        return f'{int(m["context_genes"]):,} genes'
    if axis == "view_geometry":
        return f'{int(m["context_genes"]):,} → {m["target_views"]} × {int(m["target_genes"]):,}'
    if axis == "overlap":
        return {"False": "Disjoint", "True": "Overlap permitted"}[m["overlap"]]
    if axis == "target_count":
        return {"1": "1 target", "8": "8 targets"}[m["target_views"]]
    if axis == "encoder_count":
        return {"shared": "Shared", "dual": "Separate"}[m["encoders"]]
    if axis == "alignment_recipe":
        return m["alignment"].capitalize()
    if axis == "decoder":
        return {"mlp": "MLP", "query": "Gene-query\nattention + MLP"}[m["decoder"]]
    if axis == "embedding_width":
        return f'{m["embedding_dim"]}D'
    raise ValueError(axis)


def background(axis, m):
    targets = setting("target_count", m)
    encoder = {"shared": "shared encoder", "dual": "separate encoders"}[m["encoders"]]
    if axis == "view_geometry":
        return "64D · shared encoder\nNo context–target overlap"
    if axis == "view_size":
        return f"{targets} · disjoint views"
    if axis == "target_count":
        detail = f'{m["alignment"].capitalize()} · {encoder}'
    elif axis == "encoder_count":
        detail = f'{targets} · {m["alignment"]}'
    else:
        detail = f"{targets} · {encoder}"
    return f"{geometry(m)} genes\n{detail}"


def endpoint(groups, arm, panel, metric):
    row = groups[arm, panel, metric][-1]
    if row["step"] != STEP:
        raise ValueError(f"Expected the last shared checkpoint at {STEP} for {arm}")
    return row["value"]


def has_centroid(model):
    """Only these archives contain an active, isolated centroid term at 36k."""
    return (model["alignment_active"] == "True" and model["alignment"] == "centroid"
            and model["arm"] != "M1000_128d")


def prepare_ordering(plot, models, groups):
    """Count strict orderings from the five shared draws for each available energy."""
    import numpy as np
    from replay import PaperSource, sha256  # loaded by plot.prepared_inputs()

    receipt = PaperSource()
    core = plot.EXT + "pan_cancer_probe4/"

    def verified(source):
        path = receipt.resolve(source)
        if sha256(path) != receipt.files[source]["sha256"]:
            raise ValueError(f"Changed matching probe input: {source}")
        return path

    patients = json.loads(verified(core + "patients.json").read_bytes())
    labels = np.array([p["cancer"] for p in patients])
    cancers = sorted(set(labels))
    if (len(cancers) != N_CANCERS or set(Counter(labels).values()) != {PER_CANCER}
            or len({p["patient"] for p in patients}) != N_PATIENTS
            or any(p["pan_index"] != i for i, p in enumerate(patients))):
        raise ValueError("Expected the balanced 1,056-patient matching cohort")

    protocol = json.loads(verified(core + "protocol.json").read_bytes())
    if protocol["cancers"] != cancers or len(protocol["masks"]) != 5:
        raise ValueError("Unexpected cancer roster or gene partitions")
    signatures = {protocol["signature"], *protocol["compatible_prior_signatures"]}
    observed = set()
    names = ("self_energy", "same_cancer_energy", "other_cancer_energy")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("arm", "step", "metric", "cancer", "ordered", "patients"))

    def write_counts(arm, metric, scores):
        if scores.shape != (N_PATIENTS, 3) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid {metric} scores for {arm}")
        if metric == NATIVE:
            np.testing.assert_allclose(scores.mean(0), [endpoint(groups, arm, "C", k) for k in names],
                                       rtol=0, atol=1e-12)
        own, same, other = scores.T
        ordered = (own < same) & (same < other)
        for cancer in cancers:
            writer.writerow((arm, STEP, metric, cancer, int(ordered[labels == cancer].sum()), PER_CANCER))

    for arm in sorted(set(models) - {"M1000_128d"}):
        record = json.loads(verified(core + f"results/{arm}/step_{STEP:06d}.json").read_bytes())
        family = f'{models[arm]["loss"]}_{models[arm]["alignment"]}'
        if ((record["arm"], record["step"], record["seed"], record["energy_family"]) != (arm, STEP, 0, family)
                or record["protocol_signature"] not in signatures):
            raise ValueError(f"Wrong matching experiment for {arm}")
        observed.add(record["protocol_signature"])
        folder = core + "cache/" + Path(record["cache"]).name + "/"
        done_path = verified(folder + "done.json")
        done = json.loads(done_path.read_bytes())
        source = verified(folder + "energies.npz")
        if (sha256(done_path) != record["result_sha256"] or done["energy_family"] != family
                or done["protocol_signature"] != record["protocol_signature"]
                or sha256(source) != done["files"]["energies.npz"]):
            raise ValueError(f"Unmatched energy archive for {arm}")
        with np.load(source, allow_pickle=False) as archive:
            alignment = archive["alignment"]
            if (alignment.shape != (5, N_PATIENTS, 3) or not np.isfinite(alignment).all()
                    or (alignment < 0).any() or bool(alignment.any()) != (models[arm]["alignment_active"] == "True")):
                raise ValueError(f"Missing or invalid alignment for {arm}")
            native = np.stack([archive[k] for k in ("self_energy", "same_energy", "other_energy")], axis=-1)
            np.testing.assert_allclose(archive["reconstruction"] + .95 * alignment, native, rtol=0, atol=1e-12)
        write_counts(arm, NATIVE, native.mean(axis=0))
        if has_centroid(models[arm]):
            # Centroid energy = 1/4 MSE between the two projected view embeddings.
            write_counts(arm, CENTROID, alignment.mean(axis=0))
    if len(observed) != 1:
        raise ValueError("Comparisons require the same evaluation protocol")

    # The 128D export contains only the original matching energy. Check its
    # patient ordering against the cancer summaries before using the width pair.
    wide = plot.WIDTH + f"probes/M1000_128d/step_{STEP:06d}/p4/"
    with np.load(verified(wide + "energies.npz"), allow_pickle=False) as archive:
        draws = archive["per_draw"]
        if draws.shape != (5, N_PATIENTS, 3):
            raise ValueError("Unexpected 128D matching array")
        wide_means = draws.mean(axis=0)
        np.testing.assert_allclose(wide_means, archive["mean_energies"], rtol=0, atol=1e-12)
    by_cancer = json.loads(verified(wide + "cancer_summary.json").read_bytes())
    if sorted(r["cancer"] for r in by_cancer) != cancers:
        raise ValueError("128D cancer roster differs from the 64D study")
    for r in by_cancer:
        np.testing.assert_allclose(wide_means[labels == r["cancer"]].mean(0), [r[k] for k in names],
                                   rtol=0, atol=1e-12)
    write_counts("M1000_128d", NATIVE, wide_means)
    return output.getvalue()


def ordered_counts(table, models):
    counts = {(arm, NATIVE): {} for arm in models}
    counts.update({(arm, CENTROID): {} for arm, m in models.items() if has_centroid(m)})
    for r in csv.DictReader(io.StringIO(table)):
        key, cancer, n = (r["arm"], r.get("metric")), r["cancer"], int(r["ordered"])
        if (key not in counts or not cancer or cancer in counts[key] or int(r["step"]) != STEP
                or int(r["patients"]) != PER_CANCER or not 0 <= n <= PER_CANCER):
            raise ValueError(f"Invalid patient counts for {key} / {cancer}")
        counts[key][cancer] = n
    roster = set(counts["M1000", NATIVE])
    if len(roster) != N_CANCERS or any(set(group) != roster for group in counts.values()):
        raise ValueError("All models must share the same 33 cancers")
    # Each cancer has 32 patients, so pooling counts weights cancers equally.
    return {key: sum(group.values()) for key, group in counts.items()}


def comparisons(axes, models, groups, ordering=None, *, gaps=None):
    """Orient differences toward the adopted setting, retaining the separate gap analysis."""
    if (ordering is None) == (gaps is None):
        raise ValueError("Supply either patient orderings or paired standardized gaps")
    adopted = models["M1000_128d"]
    expected = {
        "embedding_dim": 128, "encoders": "shared", "pma_slots": "1", "alignment": "centroid",
        "context_genes": "1000", "target_genes": "1000", "target_views": "8", "overlap": "False",
        "loss": "combined", "sigreg_active": "True", "decoder": "mlp",
    }
    if any(adopted[k] != v for k, v in expected.items()):
        raise ValueError("The encoder configuration differs from the figure description")
    counts = ordered_counts(ordering, models) if ordering is not None else None
    result = {}
    for spec in axes:
        axis = spec["axis"]
        fields = CHOICES[axis][1]
        pairs = [(a, b, fields) for a, b in spec["pairs"]]
        selected_pairs = {REPRESENTATIVES[axis]} if axis in REPRESENTATIVES else None
        if axis == "loss" and counts is not None:
            selected_pairs.add(("B", "J"))
        if axis == "view_geometry":
            # S1 page 4 also shows the 64D eight-target reference. Compare it
            # to the same 70/30 split and validate the one-target control below.
            pairs.insert(0, ("M1000", "S70D", (*fields, "target_views")))
        rows = []
        for a, b, keys in pairs:
            if not all(models[a][key] == adopted[key] for key in keys):
                a, b = b, a
            left, right = models[a], models[b]
            varied = {k for k in left if left[k] != right[k]} - {"arm"}
            if axis == "loss":
                varied -= {"alignment_active", "reconstruction_active", "sigreg_active"}
            if varied != set(keys) or any(left[k] != adopted[k] for k in keys):
                raise ValueError(f"Unmatched or incorrectly oriented pair for {axis}: {a}, {b}")
            pathways = tuple(endpoint(groups, a, p, "excess_hits") - endpoint(groups, b, p, "excess_hits")
                             for p in ("A", "B"))
            energy = None
            if counts is not None:
                # Choose the energy once per pair. Missing data for an expected
                # centroid model is an error, never a reason to switch metrics.
                energy = CENTROID if has_centroid(left) and has_centroid(right) else NATIVE
                matching = (100 * (counts[a, energy] - counts[b, energy]) / N_PATIENTS,)
            else:
                matching = tuple(gaps[a, STEP, k] - gaps[b, STEP, k] for k in ("patient_gap", "cancer_gap"))
            display = "view_geometry" if (a, b) == ("M1000", "B") else axis
            rows.append(Comparison(setting(display, left), setting(display, right), background(display, left),
                                   (*pathways, *matching),
                                   selected_pairs is None or (a, b) in selected_pairs, energy))
        if sum(r.representative for r in rows) != (len(selected_pairs) if selected_pairs else 1):
            raise ValueError(f"Unexpected comparison coverage for {axis}")
        result[axis] = rows
    # Show the adopted layout once, first against one 1,000-gene target and then
    # against the 70/30 split.
    first = next(r for r in result.pop("target_count") if r.representative)
    selected, control = result["view_geometry"]
    if (first.setting != selected.setting or first.alternative != control.setting
            or selected.alternative != control.alternative or control.representative):
        raise ValueError("The three view configurations do not share the expected comparisons")
    result["view_geometry"] = [first, selected]
    return {axis: [r for r in group if r.representative] for axis, group in result.items()}


def draw(plt, rows, *, standardized=False):
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def label(x, y, text, size=8.5, color=INK, bold=False, align="left"):
        ax.text(x, y, text, ha=align, va="center", color=color, size=size, linespacing=1.12,
                weight="bold" if bold else "normal")

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=1))

    def line(x1, y1, x2, y2, color=RULE, lw=0.6):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="butt", zorder=1)

    x0, x1, x2, x3, x4, x5, x6, end = 24, 114, 208, 306, 428, 531, 634, WIDTH - 24
    top, bottom = 87, (536 if standardized else 512)
    dy = (bottom - top) / sum(map(len, rows.values()))
    metrics = ((x4, x5, "Reactome", .30, 3), (x5, x6, "KEGG", .30, 3))
    if standardized:
        x7 = (x6 + end) / 2
        group_title = "Δ standardized energy gap"
        metrics += ((x6, x7, "Patient gap", 1.10, 3), (x7, end, "Cancer gap", 1.10, 3))
    else:
        group_title = "Patient matching"
        metrics += ((x6, end, "Δ ordered (pp)", 12, 2),)

    label(x0, 28, "Pretraining choices for the FoundationDX encoder", 17, bold=True)
    label(end, 29, f"{STEP:,} updates", 10, PLUM, True, "right")

    box(x1, top - 35, x2 - x1, bottom - top + 35, LAVENDER)
    label(x0, top - 12, "Design choice", 8.6, bold=True)
    label(x1 + 7, top - 12, "Tested setting", 8.6, PLUM, True)
    label(x2 + 7, top - 12, "Alternative", 8.6, bold=True)
    label(x3 + 5, top - 12, "Settings held fixed", 8.6, bold=True)
    for start, stop, text in ((x4, x6, "Δ excess pathway matches (top 20)"), (x6, end, group_title)):
        label((start + stop) / 2, top - 31, text, 9.2, INK, True, "center")
        line(start + 5, top - 22, stop - 5, top - 22)
    for start, stop, name, scale, _ in metrics:
        center = (start + stop) / 2
        label(center, top - 12, name, 8.6, INK, True, "center")
        line(start, top, start, bottom, "#DFE6EC", 0.5)
        for tick in (-1, 0, 1):
            x = center + tick * ((stop - start) / 2 - 5)
            digits = 0 if scale == int(scale) else 2
            text = f"{tick * scale:+.{digits}f}".replace("-", "−") if tick else "0"
            line(x, bottom, x, bottom + 3, "#A3B4C3")
            label(x, bottom + 10, text, 7.2, MUTED, align={-1: "left", 0: "center", 1: "right"}[tick])

    def describe(axis, group, y):
        # Merge adjacent labels independently, so the chosen configuration gets
        # a single highlighted cell next to its two distinct alternatives.
        for field, start, stop in (("setting", x1, x2), ("alternative", x2, x3), ("background", x3, x4)):
            cursor = y
            for value, items in groupby(group, key=lambda row: getattr(row, field)):
                members = list(items)
                height = dy * len(members)
                mid = cursor + height / 2
                if cursor > y:
                    line(start, cursor, stop, cursor, "#DBE3EB", .55)
                if field == "background":
                    label(start + 5, mid, value, 7.7, MUTED)
                elif field == "alternative":
                    label(start + 7, mid, value, 8.2)
                elif axis == "view_geometry" and cursor == y:
                    label(start + 7, mid, value, 8.1, PLUM, True)
                else:
                    label(start + 7, mid, value, 8.5, PLUM, True)
                cursor += height

    y = top
    for axis, group in rows.items():
        line(x0, y, end, y, "#B9C9D6", 0.7)
        middle = y + len(group) * dy / 2
        label(x0, middle, CHOICES[axis][0], 8.6, INK, True)
        describe(axis, group, y)
        for i, row in enumerate(group):
            if i:
                line(x4, y, end, y, "#E4EAF0", 0.55)
            mid = y + dy / 2
            for (start, stop, _, limit, precision), value in zip(metrics, row.differences, strict=True):
                center = (start + stop) / 2
                if abs(value) > limit:
                    raise ValueError(f"Difference outside the plotted range for {axis}")
                bar = value / limit * ((stop - start) / 2 - 5)
                h = 12
                line(center, y + 0.4, center, y + dy - 0.4, "#A3B4C3", 0.6)
                if value:
                    box(center, mid - h / 2, bar, h, TEAL if value > 0 else ORANGE)
                text = f"{value:+.{precision}f}" if value else f"{value:.{precision}f}"
                if not standardized and start == x6 and row.energy == NATIVE:
                    text += "*"
                label(center - 5 if value >= 0 else center + 5, mid, text.replace("-", "−"),
                      8.4, INK, align="right" if value >= 0 else "left")
            y += dy
    line(x0, bottom, end, bottom, "#B9C9D6", 0.7)
    line(x6, top - 37, x6, bottom)
    legend_y = bottom + (35 if standardized else 32)
    for x, color, desc in ((x0, LAVENDER, "FoundationDX setting"),
                           (153, TEAL, "Higher with tested setting"),
                           (304, ORANGE, "Higher with alternative")):
        box(x, legend_y - 4, 10, 8, color)
        label(x + 15, legend_y, desc, 8.5)
    label(end if standardized else x5, legend_y, "Δ = tested setting − alternative",
          8.5, PLUM, True, "right" if standardized else "center")
    if not standardized:
        label(x0, bottom + 53, "* Starred values use each model’s original matching energy. All other values use centroid alignment alone.",
              8.2, MUTED)
        label(x6 + 20, bottom + 25, "Energy order", 8.5, PLUM, True)
        for i, term in enumerate(("Same patient", "other patients with the same cancer", "patients with other cancers")):
            y = bottom + 38 + i * 11
            if i:
                label(x6 + 8, y, "<", 8.5, PLUM, True)
            label(x6 + 20, y, term, 8.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=figure_path("supp1_compact"))
    output = parser.parse_args().output.resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF path")
    plot = comparison_module()
    if MODE == "prepare":
        payload, layout = plot.prepared_inputs()
        axes, models, groups = plot.checked_inputs(payload, layout)
        ordering = prepare_ordering(plot, models, groups)
        comparisons(axes, models, groups, ordering)
        (DATA / plot.TABLE).write_bytes(payload)
        (DATA / plot.LAYOUT).write_text(json.dumps(layout, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (DATA / ORDERING).write_text(ordering, encoding="utf-8")
        return
    inputs = plot.checked_inputs((DATA / plot.TABLE).read_bytes(), json.loads((DATA / plot.LAYOUT).read_bytes()))
    data = comparisons(*inputs, (DATA / ORDERING).read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".compact-") as directory:
        work = Path(directory)
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"), XDG_CACHE_HOME=str(work / "cache"))
        import matplotlib.pyplot as plt

        staged = work / output.name
        meta = {"Title": "FoundationDX pretraining choices at 36,000 updates", "CreationDate": None}
        with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
            fig = draw(plt, data)
            try:
                fig.savefig(staged, format="pdf", metadata=meta)
            finally:
                plt.close(fig)
        staged.replace(output)


if __name__ == "__main__":
    main()
