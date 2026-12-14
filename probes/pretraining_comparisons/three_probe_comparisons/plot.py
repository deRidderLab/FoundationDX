"""Overlay single-slot PMA models on six probe panels per pretraining axis."""
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

OUT = Path(__file__).resolve().parent
MODELS = OUT.parent
M1000 = MODELS.parents[1]
EXT = "fdx_axis_study/extended_probes/"
INDEX = EXT + "figures_pan_cancer_recovery_energy/index.json"
P1 = EXT + "exports/probe1_summary.csv"
P2 = EXT + "exports/probe2_summary.csv"
ENERGIES = EXT + "pan_cancer_energy_gaps/summary.csv"
WIDTH = "fdx_m1000_72k_study/"
WIDTH_STUDY = WIDTH + "study.json"
WIDTH_CONFIGS = {d: WIDTH + f"config/M1000_{d}d.json" for d in (64, 128)}
WIDTH_METRICS = WIDTH + "exports/probe_metrics.csv"
WIDTH_BETWEEN = "fdx_m1000_576k_study/exports/probe2_between_metrics.csv"
MEAN = ("self_energy", "same_cancer_energy", "other_cancer_energy")
GAPS = ("patient_gap", "cancer_gap")
PANELS = {"A": ("Reactome neighbours", "Excess matches\n(out of 20)"),
          "B": ("KEGG neighbours", "Excess matches\n(out of 20)"),
          "C": ("COAD full gene tokens", "Mean between-CMS\ncosine distance"),
          "D": ("COAD native PMA", "Mean between-CMS\ncosine distance"),
          "E": ("Pan-cancer matching energy", "Native energy\n(weighted MSE)"),
          "F": ("Patient and cancer energy gaps", "Energy difference")}
COLORS = ("#2165a4", "#bc631b", "#287d64", "#7854a0", "#aa4166")
INK = "#18324d"


def read_sources():
    with (MODELS.parent / "provenance/files.csv").open(newline="") as f:
        manifest = {r["source"]: r for r in csv.DictReader(f)}
    sources = {}
    for key in (INDEX, P1, P2, ENERGIES, WIDTH_STUDY, *WIDTH_CONFIGS.values(), WIDTH_METRICS, WIDTH_BETWEEN):
        path = M1000 / manifest[key]["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]["sha256"]:
            raise ValueError(f"Changed pretraining comparison source: {key}")
        sources[key] = path
    index = json.loads(sources[INDEX].read_text())
    models = {r["arm"]: dict(r, embedding_dim=64) for r in index["models"] if int(r["pma_slots"]) == 1}
    axes = []
    for spec in index["axes"]:
        pairs = [pair for pair in spec["pairs"] if all(arm in models for arm in pair)]
        if pairs:
            axes.append({**spec, "pairs": pairs})
    scope = {(m["arm"], int(s)) for m in models.values() for s in m["available_steps"].split(";")}
    values = {}
    def add(panel, metric, r, value, source):
        key = (r["arm"], int(r["step"]), panel, metric)
        if key in values or key[:2] not in scope:
            raise ValueError(f"Unexpected or duplicate measurement {key}")
        if not math.isfinite(float(value)):
            raise ValueError(f"Nonfinite measurement {key}")
        if panel in ("A", "B", "C", "D"):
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
    with sources[P2].open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] not in models:
                continue
            if (r["cohort"],r["group"],r["mode"],r["metric"],r["slot_index"]) != ("full_coad_cms","COAD_all","raw","between","-1"):
                continue
            if r["representation"] in ("full_tokens", "mean64"):
                if int(r["n"]) != 370: raise ValueError("Unexpected Probe 2 sample count")
                panel = "C" if r["representation"] == "full_tokens" else "D"
                add(panel, "between", r, r["value"], P2)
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
                add("E" if k in MEAN else "F",k,r,r[k],ENERGIES)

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
    axes.append({"axis": "embedding_width", "title": "M1000 embedding width", "pairs": [["M1000", wide_arm]]})

    # The width study numbered native matching as Probe 4. The booklet calls it Probe 3.
    width_panels = {"A": "A", "B": "B", "F": "E", "G": "F"}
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
                r["energy_family"] = values["M1000", step, "E", "self_energy"]["energy_family"]
            add(panel, metric, r, r["value"], WIDTH_METRICS)

    # The 72k study's primary C/D table records the gap. These archived measurements
    # from the same 128D checkpoints contain the between-CMS distance used in this PDF.
    with sources[WIDTH_BETWEEN].open(newline="") as f:
        for r in csv.DictReader(f):
            if int(r["step"]) not in steps or r["model_id"] != wide_arm:
                continue
            if (r["embedding_dim"], r["metric"], r["mode"], r["cohort"], r["patients"]) != (
                "128", "between", "raw", "full_coad_cms", "370"
            ):
                raise ValueError("Unexpected width-study CMS measurement")
            panel = {"full_tokens": "C", "pooled_pma": "D"}[r["representation"]]
            if r["panel"] != panel:
                raise ValueError("Width-study CMS representation and panel disagree")
            r["arm"] = wide_arm
            add(panel, "between", r, r["value"], WIDTH_BETWEEN)

    for step in steps:
        a, b, c = (values[wide_arm, step, "E", k]["value"] for k in MEAN)
        for k, expected in zip(GAPS, (b-a, c-b)):
            if abs(values[wide_arm, step, "F", k]["value"] - expected) > 1e-12:
                raise ValueError(f"Inconsistent 128D energy gap at {step}: {k}")
    metrics = [("A","excess_hits"),("B","excess_hits"),("C","between"),("D","between")]
    metrics += [("E",k) for k in MEAN] + [("F",k) for k in GAPS]
    if set(values) != {(arm,step,panel,metric) for arm,step in scope for panel,metric in metrics}:
        raise ValueError("Incomplete panel series")
    groups = defaultdict(list)
    for (arm,step,panel,metric),r in sorted(values.items()):
        groups[(arm,panel,metric)].append(r)
    return axes,models,values,groups


def recipe(axis, model):
    if axis == "loss": return {"combined":"Combined loss","jepa":"JEPA only","expression":"Expression only"}[model["loss"]]
    if axis in ("view_size","view_geometry"): return f'{int(model["context_genes"]):,} context / {int(model["target_genes"]):,} target genes'
    if axis == "overlap": return "Overlapping views" if model["overlap"]=="True" else "Disjoint views"
    if axis == "target_count": return f'{model["target_views"]} target view' + ('' if model["target_views"]=="1" else 's')
    if axis == "encoder_count": return model["encoders"].capitalize() + " encoder design"
    if axis == "alignment_recipe": return model["alignment"].capitalize() + " alignment"
    if axis == "decoder": return model["decoder"].replace("_"," ") + " decoder"
    raise ValueError(f"Unknown single-slot comparison axis: {axis}")


def draw_axis(plt, pdf, spec, models, groups):
    from matplotlib.lines import Line2D
    from matplotlib.text import Text
    from matplotlib.ticker import MaxNLocator

    pairs = spec["pairs"]
    arms = list(dict.fromkeys(arm for pair in pairs for arm in pair))
    axis = spec["axis"]
    paired_colors = len(pairs) > 1 and len(arms) == 2 * len(pairs)
    styles = {}
    for i, arm in enumerate(arms):
        # Disjoint comparisons share one hue per pair. Its two arms use distinct symbols and lines.
        variant = i % 2 if paired_colors else i
        color = COLORS[i // 2 if paired_colors else i]
        styles[arm] = dict(color=color, marker=("o", "^", "s")[variant],
                           linestyle=("-", "--", "-.")[variant], linewidth=1.6,
                           markersize=4.2, markerfacecolor="white", markeredgewidth=1.1)

    fig = plt.figure(figsize=(11.7, 11.25))
    left, right = .09, .978
    fig.text(left, .975, spec["title"], va="top", fontsize=20, color=INK, weight="bold")
    labels = []
    for arm in arms:
        if axis == "embedding_width":
            labels.append(f"M1000 · {models[arm]['embedding_dim']}D")
        else:
            labels.append(f"{arm} · {recipe(axis, models[arm])}")
    fig.legend([Line2D([], [], **styles[a]) for a in arms], labels,
               loc="upper left", bbox_to_anchor=(left, .939), borderaxespad=0,
               ncols=len(pairs) if paired_colors else len(arms), frameon=False,
               handlelength=2.2, columnspacing=1.6, fontsize=9, labelcolor=INK)
    if len(pairs) > 1:
        pair_names = "     ·     ".join(f"{a} vs {b}" for a, b in pairs)
        fig.text(left, .871, f"Matched comparisons    {pair_names}", fontsize=9, color="#475d70")

    def draw_metric(ax, panel, metric):
        for arm in arms:
            rows = groups[(arm, panel, metric)]
            steps = [r["step"] for r in rows]
            style = styles[arm]
            if panel in "ABCD":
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

    for panels, top, bottom in (("AB", .830, .685), ("CD", .617, .472)):
        grid = fig.add_gridspec(1, 2, left=left, right=right, bottom=bottom, top=top, wspace=.26)
        for i, panel in enumerate(panels):
            ax = fig.add_subplot(grid[0, i])
            title, ylabel = PANELS[panel]
            if panel == "D":
                widths = sorted({models[a]["embedding_dim"] for a in arms})
                title += " (" + " / ".join(f"{width}D" for width in widths) + ")"
            probe = 1 if panel in "AB" else 2
            ax.set_title(f"{panel} · Probe {probe} · {title}", loc="left", fontsize=12,
                         fontweight="bold", color=INK, pad=6)
            ax.set_ylabel(ylabel, fontsize=9, color=INK)
            draw_metric(ax, panel, "excess_hits" if panel in "AB" else "between")

    families = defaultdict(list)
    for arm in arms:
        family = groups[(arm, "E", "self_energy")][0]["energy_family"]
        families[family.replace("_", " ")].append(arm)
    if len(families) == 1:
        energy_note = "Native objective · " + next(iter(families))
    else:
        family_labels = [f"{family} ({', '.join(members)})" for family, members in families.items()]
        energy_note = "Compare within objective · " + "    /    ".join(family_labels)
    fig.text(left, .406, energy_note, fontsize=8.5, color="#475d70")
    tracks = (("E", MEAN, ("Same patient", "Other patient, same cancer", "Other cancer"), .435, .238, .365),
              ("F", GAPS, ("Same cancer − same patient", "Other cancer − same cancer"), .193, .064, .149))
    for panel, metrics, titles, heading_y, bottom, top in tracks:
        title, ylabel = PANELS[panel]
        fig.text(left, heading_y, f"{panel} · Probe 3 · {title}", fontsize=12, color=INK, weight="bold")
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
    fig.supxlabel("Pretraining optimizer updates", x=.534, y=.016, fontsize=10, color=INK)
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


def main():
    axes,models,values,groups = read_sources()
    pair_count = sum(len(a["pairs"]) for a in axes)
    plotted_models = {arm for a in axes for pair in a["pairs"] for arm in pair}
    if plotted_models != set(models) or (len(axes), pair_count, len(models), len(values)) != (9, 16, 15, 810):
        raise ValueError("Unexpected single-slot PMA comparison coverage")
    with tempfile.TemporaryDirectory(dir=OUT,prefix=".render-") as work:
        temp=Path(work)
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(temp/"mpl"), XDG_CACHE_HOME=str(temp/"cache"))
        os.environ.setdefault("SOURCE_DATE_EPOCH","0")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
        name="pretraining_comparisons_three_probes.pdf"
        with PdfPages(temp/name,metadata={"Title":"Three probes across single-slot PMA pretraining models"}) as pdf:
            for spec in axes:
                draw_axis(plt, pdf, spec, models, groups)
        with (temp/"plotted_values.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f, fieldnames=list(next(iter(values.values()))),lineterminator="\n")
            writer.writeheader();writer.writerows(values[k] for k in sorted(values))
        for filename in (name,"plotted_values.csv"):
            (temp/filename).replace(OUT/filename)
    print(f"Rendered {len(axes)} axis pages covering {pair_count} comparisons and {len(values)} distinct measurements")

if __name__=="__main__":
    main()
