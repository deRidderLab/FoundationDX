"""Redraw the registered 128D M1000 figures from installed probe measurements."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

TRAJECTORY = Path(__file__).resolve().parents[1]
PROBES = TRAJECTORY.parent
STUDY = "fdx_m1000_576k_study"
EARLY = "fdx_m1000_72k_study"
sys.path.insert(0, str(PROBES / "shared"))

from replay import PaperSource

TRAJECTORY_SUMMARY = "two_probes_0_to_576000"
GAPS_SUMMARY = "pathway_and_matching_gaps_0_to_576000"
RETAINED_SUMMARIES = (TRAJECTORY_SUMMARY, GAPS_SUMMARY)

LABELS = {
    TRAJECTORY_SUMMARY: "How do pathway neighborhoods and native patient matching evolve during pretraining?",
    "cancer_pathway_checkpoint_and_gain": "Which cancer-specific pathways gained neighbors by epoch 775?",
    "cancer_pathway_gain_heatmap": "How does pathway-neighbor gain vary across the 33 cancers?",
    "cancer_pathway_patient_examples": "How do pathway neighborhoods change within individual CHOL and THCA tumors?",
    "cancer_pathway_patient_kich_kirc_relative_epochs": "How does respiratory electron transport differ between KICH and KIRC?",
    "learned_biology_reactome": "Which Reactome pathways gain gene neighbors?",
    "partner_retrieval_reactome_kegg": "How does annotated partner retrieval compare between Reactome and KEGG?",
    "pathway_gene_maps": "How does gene-token geometry change over pretraining?",
    "pathway_similarity_heatmaps": "Which gene pairs change cosine similarity?",
    "pathway_stat1_neighbors": "How do the nearest genes to STAT1 change?",
    "probe1_matched_pathway_retrieval": "Does pathway retrieval improve above coexpression-matched controls?",
    "pathway_and_matching_gaps_0_to_576000": "How do pathway neighbors and patient/cancer matching gaps evolve together?",
}


def question(name):
    return LABELS[name]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    return json.loads((PROBES / "provenance/EXPORT_MANIFEST.json").read_text())


def required_members(figures):
    names = {path for f in figures for path in (*f["saved_inputs"], f["source"])}
    helpers = (
        "plot_learned_biology", "plot_paper_biology", "paper_biology", "paper_biology_readouts",
        "paper_complexes", "pathway_geometry", "probe1_partner_retrieval",
    )
    names.update(f"{STUDY}/{module}.py" for module in helpers)
    names.add(f"{STUDY}/plan.json")
    for folder in (STUDY, EARLY):
        names.add(f"{folder}/__init__.py")
    if any(f["name"].startswith("probe1_matched") for f in figures):
        names.add(f"{STUDY}/exports/paper_biology/probe1_retrieval_summary.json")
    return sorted(names)


def draw(root, f):
    import matplotlib.pyplot as plt
    import numpy as np
    name = f["name"]
    module_name = Path(f["source"]).stem
    mod = importlib.import_module(STUDY + "." + module_name)
    if module_name == "plot_cancer_pathway_gains":
        options = {"cancer_pathway_checkpoint_and_gain": "--checkpoint-pair",
                   "cancer_pathway_patient_kich_kirc_relative_epochs": "--kidney-relative-checkpoints"}
        with patch.object(sys, "argv", [module_name] + ([options[name]] if name in options else [])):
            mod.main()
        return
    if module_name in ("plot_pathway_geometry", "plot_learned_biology"):
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": mod.INK,
                             "axes.labelcolor": mod.INK, "xtick.color": mod.GRAY,
                             "ytick.color": mod.INK, "pdf.fonttype": 42})
        folders, labels = mod.probe_inputs()
        if module_name == "plot_learned_biology":
            mod.plot_pathways(folders, labels)
        else:
            age = labels[1].removeprefix("Best checkpoint (").removesuffix(")").capitalize()
            with np.load(mod.OUTPUT) as data:
                if tuple(data["pathways"]) != mod.SELECTED:
                    raise ValueError("Unexpected gene-map pathway set")
                if name == "pathway_gene_maps":
                    mod.maps_and_scatter(data, folders, age, local=False)
                elif name == "pathway_similarity_heatmaps":
                    mod.plot_heatmaps(data, age)
                else:
                    mod.plot_anchor(data, age)
        return
    mod.main()


def visual_comparison(archived, redrawn):
    import numpy as np
    from PIL import Image, ImageChops, ImageStat
    with Image.open(archived) as first, Image.open(redrawn) as second:
        if first.size != second.size:
            raise ValueError(f"{redrawn.name} changed image dimensions from {first.size} to {second.size}")
        diff = ImageChops.difference(first.convert("RGB"), second.convert("RGB"))
        mask = np.array(diff).any(axis=2)
        return {"size_pixels": list(first.size), "identical_pixels_fraction": 1 - float(mask.mean()),
                "mean_absolute_difference_rgb255": float(np.mean(ImageStat.Stat(diff).mean))}


def render(source, root, f, output):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from trajectory_values import capture, validate_and_compare
    name = f["name"]
    inputs = {path: source.files[path]["sha256"] for path in required_members([f]) if not path.endswith(".py")}
    outfile = root / STUDY / "figures" / name
    # Some original entry points produce two panels together. Capture only the one requested.
    values, axes = {}, []
    save = Figure.savefig

    def observed_save(fig, dest, *args, **kwargs):
        if Path(dest).name == name + ".png":
            capture(fig, values, axes)
            validate_and_compare(name, root, fig)
        return save(fig, dest, *args, **kwargs)

    with matplotlib.rc_context(), patch.object(Figure, "savefig", observed_save):
        plt.rcdefaults()
        with (output / (name + ".log")).open("w") as log, redirect_stdout(log):
            draw(root, f)
    if not axes or not values:
        raise ValueError(f"No plotted data captured for {name}")
    checks = {}
    for original in f["files"]:
        path = source.resolve(original)
        if digest(path) != source.files[original]["sha256"]:
            raise ValueError(f"Original figure checksum changed: {original}")
        generated = outfile.with_suffix(path.suffix)
        with generated.open("rb") as stream:
            if path.suffix == ".pdf" and stream.read(5) != b"%PDF-":
                raise ValueError(f"Incomplete PDF {name}")
        if path.suffix == ".png":
            checks.update(visual_comparison(path, generated))
        if path.suffix == ".pdf":
            from trajectory_pdf import compare_pdf
            checks.update(compare_pdf(path, generated))
        checks[path.suffix[1:] + "_sha256"] = digest(generated)
        shutil.copyfile(generated, output / generated.name)
    if name == "probe1_matched_pathway_retrieval":
        summary = f"{STUDY}/exports/paper_biology/probe1_retrieval_summary.json"
        import numpy as np
        archived = json.loads(source.resolve(summary).read_text())
        rebuilt = json.loads((root / summary).read_text())
        def compare(a, b):
            if isinstance(a, dict):
                if a.keys() != b.keys():
                    raise ValueError("Retrieval summary keys changed")
                for key in a:
                    compare(a[key], b[key])
            elif isinstance(a, list) and a and not isinstance(a[0], str):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
            elif isinstance(a, float):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
            elif a != b:
                raise ValueError("Retrieval summary metadata changed")
        compare(archived, rebuilt)
    import numpy as np
    np.savez_compressed(output / (name + ".npz"), **values)
    (output / (name + ".axes.json")).write_text(json.dumps(axes, indent=2, allow_nan=False) + "\n")
    return {"figure": name, "question": question(name), "plot_module": f["source"],
            "entrypoint": f["entrypoint"], "inputs": inputs, "axes": len(axes),
            "numeric_arrays": len(values), "verification": "Verified source values, clipped PDF drawing coordinates, embedded image streams, and text",
            **checks}


def draw_retained(name, output):
    m1000 = PROBES.parent
    inputs = m1000 / "figure_scripts/plot_data/supp1.json"
    if name == TRAJECTORY_SUMMARY:
        sys.path.insert(0, str(m1000))
        from paper_release.probe_figures import draw_trajectory
        pdf, _ = draw_trajectory(output)
        checks = {"canonical_pdf_byte_identical": digest(pdf) == digest(TRAJECTORY / "figures" / pdf.name)}
    else:
        from plot_pathway_and_matching_gaps import draw_gaps
        checks = draw_gaps(inputs, output)
    pdf = output / (name + ".pdf")
    return {"figure": name, "question": question(name), "pdf_sha256": digest(pdf),
            "plotted_data_sha256": digest(inputs), "verification": "Verified retained checkpoint series",
            "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", required=True, help="Figure stem or all")
    parser.add_argument("--output", required=True, type=Path, help="Separate redraw directory")
    args = parser.parse_args()
    inactive = set(json.loads((PROBES / "provenance/import_receipt.json").read_text())["unavailable_before_cleanup"])
    figures = [f for f in manifest()["figures"] if not inactive.intersection(f["files"])]
    figures = [f for f in figures if f["name"] in LABELS]
    selected = [f for f in figures if args.figure in ("all", f["name"])]
    summaries = [name for name in RETAINED_SUMMARIES if args.figure in ("all", name)]
    if not (selected or summaries):
        parser.error("Choose one of " + ", ".join(LABELS))
    output = args.output.resolve()
    # Protect primary analysis, installed model/data packages and provenance from misplaced redraws.
    m1000 = PROBES.parent
    protected = ("probes", "pretraining_comparisons", "Pretraining", "Datasets", "survival_complete", "mutation_tasks",
                 "figure_scripts", "BYOD", "validation", "reviews", "archive")
    if output == m1000 or any(output.is_relative_to(m1000 / name) for name in protected):
        parser.error("Use a separate output directory outside installed M1000 analysis folders")
    output.mkdir(parents=True, exist_ok=True)
    for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[setting] = "1"
    os.environ["XDG_CACHE_HOME"] = str(output / ".cache")
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    records = [draw_retained(name, output) for name in summaries]
    if selected:
        source = PaperSource()
        with source.stage(output, required_members(selected)) as root:
            (root / STUDY / "figures").mkdir(parents=True, exist_ok=True)
            sys.path.insert(0, str(root))
            try:
                for f in selected:
                    print("Rendering", f["name"], flush=True)
                    records.append(render(source, root, f, output))
            finally:
                sys.path.remove(str(root))
    from importlib.metadata import version
    packages = ["matplotlib", "numpy", "Pillow"]
    if selected:
        packages.extend(("scipy", "scikit-learn"))
    result = {"python": sys.version.split()[0],
              "runtime": {p: version(p) for p in packages},
              "figures": records}
    report = output / ("verification.json" if args.figure == "all" else args.figure + ".verification.json")
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Verified {len(records)} figure pairs. Report: {report}")


if __name__ == "__main__":
    main()
