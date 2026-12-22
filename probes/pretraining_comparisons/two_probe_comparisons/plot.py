"""Draw the nine comparison pages of Supplementary Figure 1."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

OUT = Path(__file__).resolve().parent
MODELS = OUT.parent
M1000 = MODELS.parents[1]
EXT = "fdx_axis_study/extended_probes/"
INDEX = EXT + "figures_pan_cancer_recovery_energy/index.json"
P1 = EXT + "exports/probe1_summary.csv"
ENERGIES = EXT + "pan_cancer_energy_gaps/summary.csv"
WIDTH = "fdx_m1000_72k_study/"
WIDTH_STUDY = WIDTH + "study.json"
WIDTH_CONFIGS = {d: WIDTH + f"config/M1000_{d}d.json" for d in (64, 128)}
WIDTH_METRICS = WIDTH + "exports/probe_metrics.csv"
MEAN = ("self_energy", "same_cancer_energy", "other_cancer_energy")
GAPS = ("patient_gap", "cancer_gap")
METRICS = {"A": ("excess_hits",), "B": ("excess_hits",), "C": MEAN, "D": GAPS}
POSITIONS = (0, 1800, 3600, 7200, 18000, 36000)
# Legend order and expected (context genes, target views, genes per target view).
GEOMETRY_ARMS = {"B": (1000, 1, 1000), "S70D": (13443, 1, 5762), "M1000": (1000, 8, 1000)}
HEADINGS = {
    "loss": "Pretraining objective",
    "view_size": "Context and target size",
    "view_geometry": "View geometry and target count",
    "overlap": "Context–target overlap",
    "target_count": "Number of target views",
    "encoder_count": "Encoder architecture",
    "alignment_recipe": "JEPA alignment",
    "decoder": "Reconstruction decoder",
    "embedding_width": "Gene embedding dimension",
}
TABLE = "supp1_values.csv"
LAYOUT = "supp1_layout.json"
PANELS = {"A": ("Reactome neighbours", "Excess matches\n(out of 20)"),
          "B": ("KEGG neighbours", "Excess matches\n(out of 20)"),
          "C": ("Pan-cancer matching energy", "Native energy\n(weighted MSE)"),
          "D": ("Patient and cancer energy gaps", "Energy difference")}
COLORS = ("#2165a4", "#bc631b", "#287d64", "#7854a0", "#aa4166")
INK = "#18324d"
MUTED = "#475d70"


def read_sources():
    sys.path.insert(0, str(MODELS.parent / "shared"))
    from replay import PaperSource

    receipt = PaperSource()
    sources = {}
    for key in (INDEX, P1, ENERGIES, WIDTH_STUDY, *WIDTH_CONFIGS.values(), WIDTH_METRICS):
        path = receipt.resolve(key)
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt.files[key]["sha256"]:
            raise ValueError(f"Changed pretraining comparison source: {key}")
        sources[key] = path
    index = json.loads(sources[INDEX].read_text())
    models = {r["arm"]: dict(r, embedding_dim=64) for r in index["models"] if int(r["pma_slots"]) == 1}
    axes = []
    for spec in index["axes"]:
        pairs = [pair for pair in spec["pairs"] if all(arm in models for arm in pair)]
        if spec["axis"] == "view_geometry":
            # Show the eight-target reference from page 6 without registering a new pair.
            spec = dict(spec, arms=list(GEOMETRY_ARMS))
        if pairs:
            axes.append({**spec, "pairs": pairs, "title": HEADINGS[spec["axis"]]})
    scope = {(m["arm"], int(s)) for m in models.values() for s in m["available_steps"].split(";")}
    values = {}
    def add(panel, metric, r, value, source):
        key = (r["arm"], int(r["step"]), panel, metric)
        if key in values or key[:2] not in scope:
            raise ValueError(f"Unexpected or duplicate measurement {key}")
        if not math.isfinite(float(value)):
            raise ValueError(f"Nonfinite measurement {key}")
        if panel in ("A", "B"):
            lower, upper = float(r["lower"]), float(r["upper"])
            if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
                raise ValueError(f"Invalid confidence interval {key}")
        values[key] = dict(arm=r["arm"], step=key[1], panel=panel, metric=metric, value=float(value),
                           lower=r.get("lower",""), upper=r.get("upper",""), representation=r.get("representation",""),
                           energy_family=r.get("energy_family",""), source=source)
    with sources[P1].open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] not in models:
                continue
            if (r["cohort"],r["group"],r["metric"]) == ("balanced_pan_cancer","overall","excess_hits"):
                if int(r["n"]) != 1056: raise ValueError("Unexpected Probe 1 sample count")
                add({"Reactome":"A","KEGG":"B"}[r["collection"]], "excess_hits", r, r["value"], P1)
    with sources[ENERGIES].open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] not in models:
                continue
            if (r["seed"],r["cancer"],r["patients"],r["cancers"]) != ("0","balanced_pan_cancer","1056","33"):
                raise ValueError("Unexpected energy aggregation")
            a,b,c = (float(r[k]) for k in MEAN)
            for k, expected in zip(GAPS,(b-a,c-b)):
                if abs(expected - float(r[k])) > 1e-12: raise ValueError(f"Inconsistent {k}")
            for k in (*MEAN,*GAPS):
                add("C" if k in MEAN else "D", k, r, r[k], ENERGIES)

    study = json.loads(sources[WIDTH_STUDY].read_text())
    configs = {dim: json.loads(sources[key].read_text()) for dim, key in WIDTH_CONFIGS.items()}
    for dim, config in configs.items():
        if (config["model_config"].pop("d_model"), config["arm_config"]["slots"], config["seed"]) != (dim, 1, 0):
            raise ValueError(f"Unexpected configuration for the {dim}D width arm")
    if configs[64] != configs[128] or study["models"] != {"M1000_64d": 64, "M1000_128d": 128}:
        raise ValueError("The M1000 width comparison must vary only the embedding dimension")
    steps = sorted(step for arm, step in scope if arm == "M1000")
    if steps != study["steps"][:study["old_probe_checkpoints_reused"]] or study["training_seed"] != 0:
        raise ValueError("Width-study checkpoint ages do not match the reused 64D axis checkpoints")
    wide_arm = "M1000_128d"
    models[wide_arm] = dict(models["M1000"], arm=wide_arm, embedding_dim=128)
    scope.update((wide_arm, step) for step in steps)
    axes.append({"axis": "embedding_width", "title": HEADINGS["embedding_width"], "pairs": [["M1000", wide_arm]]})

    # The original width export keeps its historical panel letters.
    width_panels = {"A": "A", "B": "B", "F": "C", "G": "D"}
    with sources[WIDTH_METRICS].open(newline="") as f:
        for r in csv.DictReader(f):
            step = int(r["step"])
            if step not in steps or r["panel"] not in width_panels:
                continue
            panel = width_panels[r["panel"]]
            metric = r["metric"]
            if r["model_id"] == "M1000_64d":
                # The target-view comparison uses this same six-checkpoint 64D arm.
                axis_row = values["M1000", step, panel, metric]
                fields = ("value", "lower", "upper") if panel in ("A", "B") else ("value",)
                if r["imported"] != "True" or any(float(axis_row[k]) != float(r[k]) for k in fields):
                    raise ValueError(f"Reused 64D score disagrees with the axis export at {step}: {metric}")
                continue
            if (r["model_id"], r["embedding_dim"], r["cohort"]) != (wide_arm, "128", "balanced_pan_cancer"):
                raise ValueError("Unexpected width-study model or cohort")
            r["arm"] = wide_arm
            if panel in ("A", "B"):
                collection = {"A": "Reactome", "B": "KEGG"}[panel]
                if (r["collection"], r["group"], metric) != (collection, "overall", "excess_hits"):
                    raise ValueError(f"Unexpected width-study pathway metric at {step}")
            else:
                if (r["patients"], r["cancers"]) != ("1056", "33"):
                    raise ValueError("Unexpected width-study energy cohort")
                r["energy_family"] = values["M1000", step, "C", "self_energy"]["energy_family"]
            add(panel, metric, r, r["value"], WIDTH_METRICS)

    for step in steps:
        a, b, c = (values[wide_arm, step, "C", k]["value"] for k in MEAN)
        for k, expected in zip(GAPS, (b-a, c-b)):
            if abs(values[wide_arm, step, "D", k]["value"] - expected) > 1e-12:
                raise ValueError(f"Inconsistent 128D energy gap at {step}: {k}")
    if set(values) != {(arm, step, panel, metric) for arm, step in scope
                       for panel, metrics in METRICS.items() for metric in metrics}:
        raise ValueError("Incomplete panel series")
    return axes, models, values


def recipe(axis, model):
    """Describe the varying setting, keeping run IDs in the source tables."""
    if axis == "loss":
        return {"combined": "Combined loss", "jepa": "JEPA only", "expression": "Reconstruction only"}[model["loss"]]
    if axis == "view_size":
        if model["context_genes"] != model["target_genes"]:
            raise ValueError("The view-size comparison requires equally sized views")
        return f'{int(model["context_genes"]):,} genes per view'
    if axis == "view_geometry":
        return f'{int(model["context_genes"]):,} → {model["target_views"]} × {int(model["target_genes"]):,}'
    if axis == "overlap":
        return {"True": "Overlap permitted", "False": "Disjoint views"}[model["overlap"]]
    if axis == "target_count":
        return f'{model["target_views"]} target view' + ("" if model["target_views"] == "1" else "s")
    if axis == "encoder_count":
        return {"shared": "Shared encoder", "dual": "Separate encoders"}[model["encoders"]]
    if axis == "alignment_recipe":
        return model["alignment"].capitalize() + " alignment"
    if axis == "decoder":
        return {"mlp": "MLP", "query": "Gene-query attention + MLP"}[model["decoder"]]
    if axis == "embedding_width":
        return f'{model["embedding_dim"]}D'
    raise ValueError(f"Unknown single-slot comparison axis: {axis}")


def target_count_key(fig, left, right, pairs, models, styles):
    """One column per matched architecture, one line sample per target count."""
    from matplotlib.lines import Line2D

    levels = [recipe("target_count", models[a]) for a in pairs[0]]
    labels = ["Context / target genes", "View sampling", "Alignment / encoder", *levels]
    ys = (.926, .907, .888, .864, .845)
    for y, label in zip(ys, labels):
        fig.text(left, y, label, fontsize=9, weight="bold", color=INK, va="center")
    fig.add_artist(Line2D([left, right], [.876, .876], color="#ccdae5", linewidth=.7))
    start = left + .165
    step = (right - start) / len(pairs)
    for i, pair in enumerate(pairs):
        first, second = (models[a] for a in pair)
        if ([recipe("target_count", models[a]) for a in pair] != levels
                or any(first[k] != second[k] for k in first if k not in ("arm", "target_views"))):
            raise ValueError(f"Unmatched target-count legend column for {pair}")
        x = start + (i + .5) * step
        encoder = {"shared": "shared", "dual": "separate"}[first["encoders"]]
        settings = (f'{int(first["context_genes"]):,} / {int(first["target_genes"]):,}',
                    recipe("overlap", first),
                    f'{first["alignment"].capitalize()} / {encoder}')
        for y, value in zip(ys[:3], settings):
            fig.text(x, y, value, fontsize=9, color=INK, ha="center", va="center")
        for y, arm in zip(ys[3:], pair):
            fig.add_artist(Line2D([x - .022, x, x + .022], [y] * 3, markevery=[1], **styles[arm]))


def draw_key(fig, spec, models, styles, left, right):
    from matplotlib.lines import Line2D

    axis, pairs = spec["axis"], spec["pairs"]
    if axis == "target_count":
        target_count_key(fig, left, right, pairs, models, styles)
        return

    def legend(arms, x, title=None):
        key = fig.legend([Line2D([], [], **styles[a]) for a in arms], [recipe(axis, models[a]) for a in arms],
                         title=title, title_fontproperties={"weight": "bold", "size": 10},
                         loc="upper left", bbox_to_anchor=(x, .932), borderaxespad=0, borderpad=0,
                         alignment="left", ncols=len(arms), frameon=False, handlelength=2.4,
                         columnspacing=2, fontsize=10.5, labelcolor=INK)
        key.get_title().set_color(INK)

    grouped = axis in ("encoder_count", "alignment_recipe")
    if grouped:
        for x, (a, b) in zip((left, .52), pairs, strict=True):
            if models[a]["target_views"] != models[b]["target_views"]:
                raise ValueError("The two legend entries must use the same target count")
            legend((a, b), x, recipe("target_count", models[a]))
    else:
        legend(list(styles), left)


def grid_top(axis):
    """Reserve only the space needed by the legend on each comparison page."""
    if axis == "target_count":
        return .785
    if axis in ("alignment_recipe", "encoder_count"):
        return .824
    return .852


def draw_axis(plt, pdf, spec, models, groups):
    from matplotlib.text import Text
    from matplotlib.ticker import MaxNLocator

    pairs = spec["pairs"]
    axis = spec["axis"]
    arms = spec["arms"] if axis == "view_geometry" else list(dict.fromkeys(arm for pair in pairs for arm in pair))
    paired_colors = len(pairs) > 1 and len(arms) == 2 * len(pairs)
    styles = {}
    for i, arm in enumerate(arms):
        # Disjoint comparisons share one hue per pair. Its two arms use distinct symbols and lines.
        variant = i % 2 if paired_colors else i
        color = COLORS[i // 2 if paired_colors else i]
        styles[arm] = dict(color=color, marker=("o", "^", "s")[variant],
                           linestyle=("-", "--", "-.")[variant], linewidth=1.6,
                           markersize=4.2, markerfacecolor="white", markeredgewidth=1.1)

    fig = plt.figure(figsize=(11.7, 9.3))
    left, right = .09, .978
    fig.text(left, .975, spec["title"], va="top", fontsize=20, color=INK, weight="bold")
    draw_key(fig, spec, models, styles, left, right)

    def draw_metric(ax, panel, metric):
        for arm in arms:
            rows = groups[(arm, panel, metric)]
            steps = [r["step"] for r in rows]
            style = styles[arm]
            if panel in "AB":
                lo = [float(r["lower"]) for r in rows]
                hi = [float(r["upper"]) for r in rows]
                ax.fill_between(steps, lo, hi, color=style["color"], alpha=.07, linewidth=0)
                ax.vlines(steps, lo, hi, color=style["color"], alpha=.40, linewidth=.7)
            ax.plot(steps, [r["value"] for r in rows], **style, zorder=3)
        ax.set_xticks([0, 18000, 36000], ["0", "18k", "36k"])
        ax.set_xlim(-900, 37100)
        low, high = ax.get_ylim()
        ax.set_ylim(min(0, low), high)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", linewidth=.6, color="#dce3eb")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#a8b6c4")
        ax.tick_params(labelsize=8, colors="#536a80")

    neighborhood = fig.add_gridspec(1, 2, left=left, right=right, bottom=.643, top=grid_top(axis), wspace=.26)
    for i, panel in enumerate(("A", "B")):
        ax = fig.add_subplot(neighborhood[0, i])
        title, ylabel = PANELS[panel]
        ax.set_title(f"{panel} · Probe 1 · {title}", loc="left", fontsize=12,
                     fontweight="bold", color=INK, pad=6)
        ax.set_ylabel(ylabel, fontsize=9, color=INK)
        draw_metric(ax, panel, "excess_hits")

    tracks = (("C", MEAN, ("Same patient", "Other patient, same cancer", "Other cancer"), .575, .346, .521),
              ("D", GAPS, ("Same cancer − same patient", "Other cancer − same cancer"), .277, .083, .223))
    for panel, metrics, titles, heading_y, bottom, top in tracks:
        title, ylabel = PANELS[panel]
        fig.text(left, heading_y, f"{panel} · Probe 2 · {title}", fontsize=12, color=INK, weight="bold")
        grid = fig.add_gridspec(1, len(metrics), left=left, right=right, bottom=bottom, top=top, wspace=.26)
        subplots = []
        for i, (metric, subtitle) in enumerate(zip(metrics, titles)):
            ax = fig.add_subplot(grid[0, i])
            ax.set_title(subtitle, loc="left", fontsize=10, color=INK, pad=5)
            if i == 0:
                ax.set_ylabel(ylabel, fontsize=9, color=INK)
            draw_metric(ax, panel, metric)
            subplots.append(ax)
        lower = min(a.get_ylim()[0] for a in subplots)
        upper = max(a.get_ylim()[1] for a in subplots)
        for ax in subplots:
            ax.set_ylim(lower, upper)
    fig.supxlabel("Pretraining optimizer updates", x=.534, y=.025, fontsize=10, color=INK)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in fig.findobj(Text):
        if not label.get_visible() or not label.get_text():
            continue
        box = label.get_window_extent(renderer)
        if box.x0 < -1 or box.x1 > fig.bbox.x1 + 1 or box.y0 < -1 or box.y1 > fig.bbox.y1 + 1:
            raise ValueError(f"Clipped plot label in {axis}: {label.get_text()}")
    pdf.savefig(fig)
    plt.close(fig)


def prepared_inputs():
    axes, models, values = read_sources()
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(next(iter(values.values()))), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values[key] for key in sorted(values))
    payload = table.getvalue().encode()
    return payload, {"axes": axes, "models": models, "table_sha256": hashlib.sha256(payload).hexdigest()}


def checked_inputs(payload, layout):
    if hashlib.sha256(payload).hexdigest() != layout["table_sha256"]:
        raise ValueError("Changed pretraining comparison measurements")
    axes, models = layout["axes"], layout["models"]
    pairs = [pair for spec in axes for pair in spec["pairs"]]
    if ([(spec["axis"], spec["title"]) for spec in axes] != list(HEADINGS.items())
            or (len(pairs), len(models)) != (16, 15)):
        raise ValueError("Unexpected page headings or comparison coverage")
    if set(models) != {arm for pair in pairs for arm in pair}:
        raise ValueError("The comparisons and plotted models differ")
    geometry = axes[2]
    if (geometry["axis"] != "view_geometry" or geometry["pairs"] != [["B", "S70D"]]
            or geometry["arms"] != list(GEOMETRY_ARMS) or ["B", "M1000"] not in axes[4]["pairs"]):
        raise ValueError("Expected page 4 to include the 64D M1000 reference from page 6")
    for arm, expected in GEOMETRY_ARMS.items():
        model = models[arm]
        dims = tuple(int(model[key]) for key in ("context_genes", "target_views", "target_genes"))
        if model["embedding_dim"] != 64 or model["overlap"] != "False" or dims != expected:
            raise ValueError(f"Unexpected page 4 configuration for {arm}")

    groups = defaultdict(list)
    identities = set()
    for row in csv.DictReader(io.StringIO(payload.decode())):
        arm, panel, metric = (row["arm"], row["panel"], row["metric"])
        row["step"] = int(row["step"])
        fields = ("value", "lower", "upper") if panel in ("A", "B") else ("value",)
        for field in fields:
            row[field] = float(row[field])
            if not math.isfinite(row[field]):
                raise ValueError(f"Invalid pretraining comparison measurement for {arm} / {metric}")
        identity = (arm, panel, metric, row["step"])
        if identity in identities:
            raise ValueError(f"Duplicate pretraining comparison measurement {identity}")
        identities.add(identity)
        groups[(arm, panel, metric)].append(row)
    expected = {(arm, panel, metric, step) for arm in models for panel, metrics in METRICS.items()
                for metric in metrics for step in POSITIONS}
    if identities != expected:
        raise ValueError("Expected 630 distinct measurements across 90 model checkpoints")
    for group in groups.values():
        group.sort(key=lambda row: row["step"])
    return axes, models, groups


def write_pdf(output, payload, layout):
    axes, models, groups = checked_inputs(payload, layout)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".comparisons-") as directory:
        work = Path(directory)
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"), XDG_CACHE_HOME=str(work / "cache"))
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        staged = work / "comparisons.pdf"
        metadata = {"Title": "Two probes across single-slot PMA pretraining models",
                    "CreationDate": datetime.fromtimestamp(0, tz=timezone.utc)}
        with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}), PdfPages(staged, metadata=metadata) as pdf:
            for spec in axes:
                draw_axis(plt, pdf, spec, models, groups)
        staged.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output PDF path")
    args = parser.parse_args()
    inputs = M1000 / "figure_scripts/plot_data"
    write_pdf(args.output.resolve(), (inputs / TABLE).read_bytes(), json.loads((inputs / LAYOUT).read_bytes()))


if __name__ == "__main__":
    main()
