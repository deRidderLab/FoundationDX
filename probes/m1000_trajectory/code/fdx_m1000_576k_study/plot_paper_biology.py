"""Validate and render the four frozen checkpoint biology comparisons."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np

from .paper_biology import EARLY, MODEL, OUT, PROGRAMS, SEED, STUDY, epoch, read_json, steps
from .paper_biology_readouts import MUTATION_COLUMNS, within_r2
from .plot_learned_biology import BLUE, GRAY, INK, ORANGE, TEAL, save, style_axis


BOOTSTRAPS = 2000
COLORS = (GRAY, BLUE, ORANGE)
MARKERS = ("o", "o", "D")


def checkpoint(step):
    stage = EARLY if step == 0 else STUDY
    folder = stage / "probes" / MODEL / f"step_{step:06d}"
    return read_json(folder / "done.json")["source"]["checkpoint_sha256"]


def load_checkpoint_result(stem, step):
    with np.load(OUT / f"{stem}_{step:06d}.npz") as data:
        if data["step"].item() != step or data["checkpoint"].item() != checkpoint(step):
            raise ValueError(f"{stem} uses a different checkpoint")
        return dict(data)


def page_legend(fig, handles, *, left=.045, y=.88):
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(left, y),
        ncol=len(handles), frameon=False, borderaxespad=0,
        handletextpad=.45, columnspacing=1.2,
    )


def point_handles(labels):
    return [
        Line2D([], [], ls="none", marker=marker, color=color,
               markerfacecolor="white" if index == 0 else color, ms=6, label=label)
        for index, (label, color, marker) in enumerate(zip(labels, COLORS, MARKERS))
    ]


def paired_bootstrap_weights(groups):
    rng = np.random.default_rng(SEED + 8)
    draws = np.concatenate([
        rng.choice(rows, size=(BOOTSTRAPS, len(rows)), replace=True)
        for rows in (np.flatnonzero(groups == cancer) for cancer in np.unique(groups))
    ], axis=1)
    weights = np.zeros((BOOTSTRAPS, len(groups)))
    np.add.at(weights, (np.arange(BOOTSTRAPS)[:, None], draws), 1 / len(groups))
    return weights


def plot_layers(labels):
    initial, trained = [load_checkpoint_result("layers", step) for step in steps()]
    np.testing.assert_array_equal(initial["rows"], trained["rows"])
    np.testing.assert_array_equal(initial["cancers"], trained["cancers"])
    for result in (initial, trained):
        if result["conditions"].tolist() != ["intact", "shuffled"]:
            raise ValueError("Unknown layer probe condition order")
        np.testing.assert_allclose(result["scores"][0, :, -1], result["intact_final_reference"],
                                   atol=1e-10, rtol=1e-10)
    values = np.stack([initial["scores"], trained["scores"]])
    groups = trained["cancers"]
    draws = np.einsum("bn,ecnl->ecbl", paired_bootstrap_weights(groups), values)
    intervals = np.percentile(draws, [2.5, 97.5], axis=2)
    gain = values[:, 0] - values[:, 1]
    gain_limits = np.percentile(draws[:, 0] - draws[:, 1], [2.5, 97.5], axis=1)
    fig, (ax, lift_ax) = plt.subplots(1, 2, figsize=(10.1, 4.55), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.11, right=.978, bottom=.24, top=.73, wspace=.34)
    fig.text(.043, .941, "Where pathway organization appears in the encoder", fontsize=16, weight="bold")
    handles = [
        Line2D([], [], color=color, lw=1.7, label=label)
        for color, label in zip(COLORS, labels)
    ] + [
        Line2D([], [], color=INK, lw=1.4, ls=style, marker=marker, ms=4, label=condition)
        for style, marker, condition in (("-", "o", "Intact profiles"), ("--", "s", "Within-cancer shuffle"))
    ]
    page_legend(fig, handles)
    x = np.arange(values.shape[-1])
    for i, color in enumerate(COLORS[:2]):
        for j, (style, marker) in enumerate((("-", "o"), ("--", "s"))):
            lo, hi = intervals[:, i, j]
            ax.fill_between(x, lo, hi, alpha=.13, color=color, linewidth=0)
            ax.plot(x, values[i, j].mean(axis=0), ls=style, marker=marker, ms=4,
                    mfc=color if j == 0 else "white", lw=1.65, color=color)
        lo, hi = gain_limits[:, i]
        lift_ax.fill_between(x, lo, hi, alpha=.16, color=color, linewidth=0)
        lift_ax.plot(x, gain[i].mean(axis=0), marker="o", ms=4, lw=1.65, color=color)
    for panel in (ax, lift_ax):
        panel.set_xticks(x, ["Input", *[f"Block {i}" for i in x[1:]]])
        panel.set_xlim(-.13, len(x) - .87)
        panel.axhline(0, lw=.8, color=GRAY, alpha=.65)
        style_axis(panel, grid_axis="y")
    ax.set_title("Reactome neighbor enrichment", loc="left", fontsize=10.5, weight="bold", pad=10)
    ax.set_ylabel("Same-pathway neighbors above chance")
    ax.yaxis.set_major_locator(MaxNLocator(6))
    lift_ax.set_title("Lift on intact expression profiles", loc="left", fontsize=10.5, weight="bold", pad=10)
    lift_ax.set_ylabel("Intact minus shuffled enrichment")
    lift_ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.text(.043, .047,
             f"{len(groups)} tumors from {len(np.unique(groups))} cancers. Each gene was shuffled independently within cancer.\n"
             "Bands show paired 95% patient bootstrap intervals for the fixed shuffle.",
             fontsize=8.5, color=GRAY, linespacing=1.5)
    save(fig, "paper_pathway_layers")
    return {
        "intact": values[:, 0].mean(axis=1).tolist(),
        "shuffled": values[:, 1].mean(axis=1).tolist(),
        "intact_minus_shuffled": gain.mean(axis=1).tolist(),
        "difference_interval": np.moveaxis(gain_limits, 0, -1).tolist(),
        "patients": len(groups),
    }


def masked_intervals(targets, predictions, groups):
    rng = np.random.default_rng(SEED + 9)
    sse = np.zeros((len(targets), BOOTSTRAPS, predictions.shape[-1]))
    sst = np.zeros((len(targets), BOOTSTRAPS))
    for cancer in np.unique(groups):
        rows = np.flatnonzero(groups == cancer)
        sample = rng.choice(rows, size=(BOOTSTRAPS, len(rows)), replace=True)
        obs = targets[:, sample]
        residual = predictions[:, sample] - obs[..., None]
        sse += ((residual - residual.mean(axis=2, keepdims=True)) ** 2).sum(axis=2)
        sst += ((obs - obs.mean(axis=2, keepdims=True)) ** 2).sum(axis=2)
    return np.percentile(1 - sse / sst[..., None], [2.5, 97.5], axis=1)


def plot_masked(labels):
    for step in steps():
        load_checkpoint_result("masked_features", step)
    with np.load(OUT / "masked_scores.npz") as data:
        groups = data["cancers"]
        patients = data["test_rows"]
        targets, predictions, scores = (data[key] for key in ("targets", "predictions", "scores"))
        visible, withheld = (data[key] for key in ("visible_sizes", "withheld_sizes"))
        np.testing.assert_array_equal(data["steps"], steps())
        np.testing.assert_array_equal(data["accessions"], list(PROGRAMS))
    for y, p, stated in zip(targets, predictions, scores):
        np.testing.assert_allclose(within_r2(y[:, None], p, groups), stated, atol=1e-12)
    lo, hi = masked_intervals(targets, predictions, groups)
    methods = (*labels, "Visible-expression ridge")
    fig, ax = plt.subplots(figsize=(8.55, 4.05))
    fig.subplots_adjust(left=.28, right=.972, bottom=.23, top=.735)
    fig.text(.043, .939, "Recovering pathway scores with all member genes hidden", fontsize=15, weight="bold")
    page_legend(fig, point_handles(methods))
    y = np.arange(len(PROGRAMS))[::-1]
    for i, (shift, color, marker) in enumerate(zip((.19, 0, -.19), COLORS, MARKERS)):
        values = scores[:, i]
        ax.errorbar(values, y + shift, xerr=[values - lo[:, i], hi[:, i] - values],
                    marker=marker, color=color, ms=5.8, mfc="white" if i == 0 else color,
                    linewidth=1.1, linestyle="none", capsize=2.2)
    left = .05 * np.floor((lo.min() - .012) / .05)
    ax.set_xlim(left, 1.012)
    ax.xaxis.set_major_locator(MultipleLocator(.05 if left > .55 else .2))
    ax.set_ylim(-.48, len(y) - .52)
    ax.set_yticks(y, PROGRAMS.values())
    ax.set_xlabel("Held-out within-cancer R²", labelpad=8)
    style_axis(ax)
    fig.text(.043, .046,
             f"{len(patients)} held-out tumors from {len(np.unique(groups))} cancers. Targets use only the withheld genes.\n"
             "All methods see the same genes for each task. Whiskers show 95% patient bootstrap intervals.",
             fontsize=8.5, color=GRAY, linespacing=1.5)
    save(fig, "paper_masked_pathway_recovery")
    return {
        "programs": list(PROGRAMS.values()), "methods": ["epoch0", "best", "expression_ridge"],
        "r2": scores.tolist(),
        "interval": np.moveaxis(np.stack([lo, hi]), 0, -1).tolist(),
        "withheld_genes": withheld.tolist(), "visible_genes": visible.tolist(),
        "test_patients": len(patients),
    }


def plot_mutation(labels):
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    load_checkpoint_result("mutation_features", steps()[1])
    table = pd.read_csv(OUT / "mutation_scores.csv")
    auc = [f"auroc_{method}" for method in MUTATION_COLUMNS]
    ap = [f"ap_{method}" for method in MUTATION_COLUMNS]
    with np.load(OUT / "mutation_predictions.npz") as data:
        np.testing.assert_array_equal(data["steps"], steps())
        np.testing.assert_array_equal(data["methods"], MUTATION_COLUMNS)
        patients = len(np.unique(data["rows"]))
        for record in table.itertuples():
            in_fold = (data["task_ids"] == record.task) & (data["fold"] == record.fold)
            y = data["labels"][in_fold]
            probabilities = data["predictions"][in_fold]
            np.testing.assert_allclose(
                [roc_auc_score(y, prob) for prob in probabilities.T],
                [getattr(record, name) for name in auc], atol=1e-12,
            )
            np.testing.assert_allclose(
                [average_precision_score(y, prob) for prob in probabilities.T],
                [getattr(record, name) for name in ap], atol=1e-12,
            )
    tasks = table.groupby(["cancer", "gene"], sort=True)
    if not (tasks["fold"].nunique() == 5).all():
        raise ValueError("Mutation tasks must have all five held-out folds")
    by_task = tasks[auc + ap].mean().reset_index()
    n_tasks = len(by_task)
    legacy = pd.read_csv(EARLY / "exports/mutation_macro.csv")
    initial = legacy[(legacy.model_id == MODEL) & (legacy.step == 0) & (legacy["head"] == "pma_native")]
    np.testing.assert_allclose(by_task[auc[0]].mean(), initial.auc.item(), atol=1e-12)
    macro = by_task[auc].mean().to_numpy()
    values = np.vstack([macro, by_task[auc].to_numpy()])
    methods = (*labels, "Expression logistic")
    fig, ax = plt.subplots(figsize=(8.45, 9))
    fig.subplots_adjust(left=.228, right=.972, bottom=.102, top=.835)
    fig.text(.043, .955, "DNA mutation prediction from tumor RNA", fontsize=16, weight="bold")
    page_legend(fig, point_handles(methods), y=.922)
    fig.text(.043, .877, f"Mean AUROC  {macro[0]:.3f} at epoch 0  ·  {macro[1]:.3f} at {labels[1].lower()}  ·  "
             f"{macro[2]:.3f} for expression", color=INK, fontsize=9.8)
    y = np.r_[n_tasks + .35, np.arange(n_tasks - 1, -1, -1)]
    ax.axhspan(y[0] - .55, y[0] + .55, color="#E9F1F8", zorder=0)
    for i in range(1, n_tasks):
        if by_task.cancer.iloc[i] != by_task.cancer.iloc[i - 1]:
            ax.axhline(n_tasks - i - .5, color="#E4EBF2", lw=.8, zorder=0)
    ax.hlines(y + .09, values[:, 0], values[:, 1], color="#ADBDCC", linewidth=1.4)
    for i, (color, marker, shift) in enumerate(zip(COLORS, MARKERS, (.09, .09, -.19))):
        ax.plot(values[:, i], y + shift, ls="none", marker=marker, ms=5.4, color=color,
                mfc="white" if i == 0 else color, zorder=3)
    tick_labels = ["Mean across tasks"] + [f"{t.cancer}  ·  {t.gene}" for t in by_task.itertuples()]
    ax.set_yticks(y, tick_labels)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(-.58, y[0] + .63)
    ax.set_xlim(min(.45, values.min() - .025), max(.86, values.max() + .025))
    ax.axvline(.5, color=GRAY, lw=.8, alpha=.7)
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.set_xlabel("Held-out AUROC", labelpad=7)
    style_axis(ax)
    fig.text(.043, .028, f"{n_tasks} cancer and mutation tasks, {patients:,} unique patients, and five identical outer folds per method.",
             fontsize=8.5, color=GRAY)
    save(fig, "paper_mutation_prediction")
    return {
        "methods": MUTATION_COLUMNS, "macro_auroc": macro.tolist(), "macro_ap": by_task[ap].mean().to_list(),
        "improved_over_initial": int((by_task[auc[1]] > by_task[auc[0]]).sum()),
        "higher_than_expression": int((by_task[auc[1]] > by_task[auc[2]]).sum()),
        "tasks": n_tasks, "patients": patients, "scores": by_task.to_dict(orient="records"),
    }


def plot_complexes(labels):
    from .paper_complexes import CORUM_SHA256, SOURCE

    with np.load(OUT / "complex_pairs.npz") as data:
        pairs, rows, correlations = (data[key] for key in ("pairs", "tumor_rows", "correlations"))
        np.testing.assert_array_equal(data["corum_sha256"].item(), CORUM_SHA256)
        caliper = data["caliper"].item()
        eligible = data["eligible_positives"].item()
    anchors, index, pair_counts = np.unique(pairs[:, 0], return_inverse=True, return_counts=True)
    ranks = []
    for step in steps():
        result = load_checkpoint_result("complex_ranks", step)
        np.testing.assert_array_equal(result["anchors"], anchors)
        np.testing.assert_array_equal(result["tumor_rows"], rows)
        np.testing.assert_array_equal(result["corum_sha256"].item(), CORUM_SHA256)
        if result["ranks"].shape != (len(pairs), 2) or np.any(result["ranks"] < 1):
            raise ValueError("Malformed complex partner ranks")
        ranks.append(result["ranks"])
    rank_cutoffs = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    recall = np.array([
        [[np.mean(np.bincount(index, weights=ranking[:, pair_class] <= k) / pair_counts)
          for k in rank_cutoffs] for pair_class in (0, 1)]
        for ranking in ranks
    ])
    gap = recall[:, 0] - recall[:, 1]
    fig, (ax, gap_ax) = plt.subplots(1, 2, figsize=(10.1, 4.55), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.10, right=.975, bottom=.232, top=.73, wspace=.34)
    fig.text(.043, .942, "Retrieval of known protein complex partners within pathways", fontsize=15.5, weight="bold")
    handles = [
        Line2D([], [], color=color, label=label) for color, label in zip(COLORS, labels)
    ] + [
        Line2D([], [], color=INK, lw=1.4, ls=line, marker=marker, ms=4, label=pair_class)
        for line, marker, pair_class in (("-", "o", "CORUM partners"), ("--", "s", "Coexpression-matched pairs"))
    ]
    page_legend(fig, handles)
    for i, color in enumerate(COLORS[:2]):
        for j, (line, marker) in enumerate((("-", "o"), ("--", "s"))):
            ax.plot(rank_cutoffs, recall[i, j], color=color, ls=line, marker=marker,
                    mfc=color if j == 0 else "white", ms=4, lw=1.6)
        gap_ax.plot(rank_cutoffs, gap[i], color=color, marker="o", ms=4, lw=1.6)
    for panel in (ax, gap_ax):
        panel.set_xscale("log")
        panel.set_xticks([1, 5, 20, 100, 500, 1000], ["1", "5", "20", "100", "500", "1k"])
        panel.minorticks_off()
        panel.set_xlim(.89, 1130)
        panel.axvline(20, lw=.8, ls=":", color=GRAY)
        panel.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        panel.yaxis.set_major_locator(MaxNLocator(6))
        panel.set_xlabel("Top k neighbors", labelpad=7)
        style_axis(panel, grid_axis="y")
    ax.set_title("Partner and comparison retrieval", loc="left", fontsize=10.5, weight="bold", pad=9)
    ax.set_ylabel("Pairs retrieved")
    gap_ax.set_title("Retrieval above matched pairs", loc="left", fontsize=10.5, weight="bold", pad=9)
    gap_ax.set_ylabel("Partner minus comparison rate")
    gap_ax.yaxis.set_major_locator(MultipleLocator(.01))
    gap_ax.axhline(0, lw=.8, color=GRAY, alpha=.65)
    fig.text(.043, .048,
             f"{len(pairs):,} matched ordered pairs across {len(anchors):,} anchor genes. Ranks use mean cosine similarity across {len(rows)} tumors.\n"
             "Comparison pairs share the anchor and a broad Reactome pathway with the known pair. Each anchor receives equal weight.",
             fontsize=8.5, color=GRAY, linespacing=1.5)
    save(fig, "paper_complex_partner_recall")
    at20 = np.flatnonzero(rank_cutoffs == 20).item()
    return {
        "ordered_pairs": len(pairs), "eligible_before_matching": eligible, "anchors": len(anchors),
        "tumors": len(rows), "pair_classes": ["corum_partner", "matched_comparison"],
        "at20": recall[:, :, at20].tolist(),
        "gap_at20": gap[:, at20].tolist(), "ranks": rank_cutoffs.tolist(), "recall": recall.tolist(),
        "maximum_coexpression_mismatch": caliper,
        "median_coexpression_mismatch": float(np.median(np.abs(correlations[:, 0] - correlations[:, 1]))),
        "corum_url": SOURCE, "corum_sha256": CORUM_SHA256,
    }


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK, "pdf.fonttype": 42,
    })
    labels = tuple(f"Epoch {epoch(step):g}" for step in steps())
    summary = {
        "steps": steps(), "epochs": labels,
        "layer_enrichment": plot_layers(labels), "masked_pathway": plot_masked(labels),
        "mutation": plot_mutation(labels), "complex_retrieval": plot_complexes(labels),
    }
    temporary = OUT / f".summary.{os.getpid()}.json"
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, OUT / "summary.json")


if __name__ == "__main__":
    main()
