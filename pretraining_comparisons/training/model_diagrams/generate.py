"""Source-checked, vector diagrams of the 14 completed FoundationDX pretraining comparison models.

Run from the repository root with the study's Python environment:
    python -B pretraining_comparisons/training/model_diagrams/generate.py

This documentation generator builds the original model classes on CPU to check
architecture metadata. It never reads training data, loads checkpoints, submits
jobs, changes the frozen protocol, or performs optimization.
"""
from __future__ import annotations

import gc
import os
import shutil
import tempfile
import hashlib
import html
import json
import re
import sys
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent / "fdx_pretraining_comparisons"
M1000 = OUT.parents[2]
SHARED = M1000 / "probes/shared"
METHODS = M1000 / "probes/pretraining_comparisons/original_probes/code/docs"
PROBE_LINK = "../../../probes/pretraining_comparisons/original_probes/code/docs/"
BOOK_LINK = "../../../figure_scripts/figures/supp1.pdf#page=2"
MATCH_METHOD = M1000 / "probes/pretraining_comparisons/extended_probes/code/docs/probe_04_pan_cancer_energy_gaps.md"
MATCH_LINK = "../../../" + MATCH_METHOD.relative_to(M1000).as_posix()

ORDER = ["B", "R", "J", "S70D", "S70O", "S250", "M1000", "M250", "M70",
         "P70", "P70-8", "D70", "D70-8", "Q1"]
TITLES = {
    "B": "Baseline · combined loss · disjoint 1,000 / 1,000 views",
    "R": "Expression reconstruction only · disjoint 1,000 / 1,000 views",
    "J": "JEPA only · projected centroid · disjoint 1,000 / 1,000 views",
    "S70D": "70 / 30 views · disjoint · one shared encoder",
    "S70O": "70 / 30 views · overlap allowed · one shared encoder",
    "S250": "Small views · disjoint 250 / 250 genes",
    "M1000": "Eight target views · disjoint 1,000 / 1,000 genes",
    "M250": "Eight target views · disjoint 250 / 250 genes",
    "M70": "Eight target views · 70 / 30 · overlap allowed",
    "P70": "Pooled predictor · 70 / 30 · one shared encoder",
    "P70-8": "Pooled predictor · 70 / 30 · eight target views",
    "D70": "Two trainable encoders · pooled predictor · one target view",
    "D70-8": "Two trainable encoders · pooled predictor · eight target views",
    "Q1": "Gene-ID query decoder · one PMA seed / output slot",
}
COLORS = {
    "ink": "#18304B", "muted": "#52647A", "line": "#73869B",
    "panel": "#F6F8FC", "blue": "#1964A1", "blue_fill": "#EAF3FC",
    "teal": "#087C7E", "teal_fill": "#E6F5F1", "purple": "#7045AF",
    "purple_fill": "#F2EDFA", "amber": "#996000", "amber_fill": "#FFF4DD",
    "red": "#B1463D", "red_fill": "#FCEEEB", "grey": "#E9EDF2",
}
plt.rcParams.update({
    "svg.hashsalt": "m1000-axis", "font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none",
    "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_models(cfg, build):
    """Fail rather than draw a graph inconsistent with the actual build path."""
    import torch

    assert set(ORDER) == set(cfg["arms"]), "Update diagrams for a changed arm inventory"
    mc = cfg["model_config"]
    assert mc == {
        "architecture": "shared_encoder", "d_model": 64, "dropout": 0.1,
        "n_genes": 19205, "n_heads": 4, "n_inducing": 128, "n_layers": 4,
    }, "Update fixed architecture annotations when the configuration changes"
    assert cfg["loss"]["pooled_weight"] == .95
    assert cfg["loss"]["sigreg_weight"] == .05
    assert cfg["loss"]["auxiliary_weight"] == 1.
    assert cfg["training"]["batch_size"] == 32
    assert cfg["checkpoint_steps"] == [0, 1800, 3600, 7200, 18000, 36000]
    result = {}
    for arm_id in ORDER:
        arm = cfg["arms"][arm_id]
        model, optimizer = build(arm_id, device="cpu")
        enc = model.backbone.global_encoder
        encoders = [enc]
        target = getattr(model, "target_backbone", None)
        assert (target is not None) == (arm["encoders"] == "dual"), arm_id
        if target is not None:
            target_enc = target.global_encoder
            encoders.append(target_enc)
            context_params, target_params = list(enc.parameters()), list(target_enc.parameters())
            assert len(context_params) == len(target_params)
            assert all(a is not b and torch.equal(a, b)
                       for a, b in zip(context_params, target_params)), arm_id
        for encoder in encoders:
            assert len(encoder.isabs) == 4, arm_id
            assert encoder.gene_emb.weight.shape == (19205, 64), arm_id
            assert encoder.value_proj.in_features == 1 and encoder.value_proj.out_features == 64
            assert encoder.pma.S.shape == (arm["slots"], 64), arm_id
            assert encoder.pma.mab.attn.num_heads == 4, arm_id
            assert all(block.I.shape == (128, 64) for block in encoder.isabs), arm_id
            assert all(block.mab1.attn.num_heads == 4 and block.mab2.attn.num_heads == 4
                       for block in encoder.isabs), arm_id
            assert all(p.requires_grad for p in encoder.parameters()), arm_id
        predictor = getattr(model, "predictor", None)
        assert (predictor is not None) == (arm["alignment"] == "predictor"), arm_id
        if predictor is not None:
            assert isinstance(predictor[0], torch.nn.LayerNorm)
            assert (predictor[1].in_features, predictor[1].out_features) == (64, 128)
            assert (predictor[3].in_features, predictor[3].out_features) == (128, 64)
        query = getattr(model, "query_attention", None)
        assert (query is not None) == (arm["decoder"] == "query"), arm_id
        if query is not None:
            assert query.embed_dim == 64 and query.num_heads == 4 and query.dropout == 0.
        if arm["loss"] == "jepa":
            assert model.decoder is None, arm_id
        else:
            assert (model.decoder[0].in_features, model.decoder[0].out_features) == (128, 128)
            assert (model.decoder[2].in_features, model.decoder[2].out_features) == (128, 1)
        if arm_id == "R":
            assert model.arm["objective"] == "recon_only"
        elif arm_id in ("B", "J"):
            assert model.arm["objective"] == "centroid" and model.arm["projector"]
        result[arm_id] = {
            **arm,
            "active_alignment": "none" if arm["loss"] == "expression" else arm["alignment"],
            "active_decoder": "none" if arm["loss"] == "jepa" else arm["decoder"],
            "implementation": f"{type(model).__module__}.{type(model).__name__}",
            "layers_per_encoder": len(enc.isabs),
            "inducing_tokens_per_block": int(enc.isabs[0].I.shape[0]),
            "slot_shape_per_patient": [arm["slots"], 64],
            "both_encoder_branches_trainable": True,
            "dual_cloned_independent_initialization": target is not None,
        }
        del model, optimizer
        gc.collect()
    return result


def canvas():
    fig, ax = plt.subplots(figsize=(18, 12.4))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 180), ylim=(0, 124), aspect="equal")
    ax.axis("off")
    return fig, ax


def text(ax, x, y, value, size=11, color=None, weight="normal", ha="left", va="center", **kw):
    return ax.text(x, y, value, fontsize=size, color=color or COLORS["ink"],
                   fontweight=weight, ha=ha, va=va, linespacing=1.4, **kw)


def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1",
                               facecolor=COLORS["panel"], edgecolor="#DEE5EE", linewidth=.8))
    text(ax, x + 2, y + h - 3, title, size=12, weight="bold", color=COLORS["muted"])


def box(ax, x, y, w, h, title, body="", theme="blue", title_size=11.6, body_size=10.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.85",
                               facecolor=COLORS.get(theme + "_fill", "white"),
                               edgecolor=COLORS.get(theme, COLORS["line"]), linewidth=1.1))
    if body:
        text(ax, x + w / 2, y + h - 2.2, title, size=title_size,
             color=COLORS.get(theme, COLORS["ink"]), weight="bold", ha="center")
        text(ax, x + w / 2, y + (h - 4.5) / 2 + .32, body, size=body_size, ha="center")
    else:
        text(ax, x + w / 2, y + h / 2, title, size=title_size,
             color=COLORS.get(theme, COLORS["ink"]), weight="bold", ha="center")


def arrow(ax, start, end, color=None, lw=1.4, style="-", **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                color=color or COLORS["line"], linewidth=lw,
                                linestyle=style, shrinkA=1, shrinkB=1, **kw))


def route(ax, vertices, color=None, lw=1.4, style="-"):
    color = color or COLORS["line"]
    if len(vertices) > 2:
        path = MplPath(vertices[:-1], [MplPath.MOVETO] + [MplPath.LINETO] * (len(vertices) - 2))
        ax.add_patch(PathPatch(path, fill=False, color=color, linewidth=lw, linestyle=style))
    arrow(ax, vertices[-2], vertices[-1], color=color, lw=lw, style=style)


def badge(ax, x, title, value, theme="blue"):
    ax.add_patch(FancyBboxPatch((x, 100), 41.2, 7.3, boxstyle="round,pad=0,rounding_size=.8",
                               facecolor=COLORS[theme + "_fill"], edgecolor="none"))
    text(ax, x + 2, 104.7, title.upper(), size=8.6, weight="bold", color=COLORS[theme])
    text(ax, x + 2, 102, value, size=11.3, weight="bold")


def alignment_panel(ax, arm):
    active = arm["active_alignment"]
    title = "02  JEPA objective" if active != "none" else "02  JEPA branch · inactive"
    panel(ax, 3, 17, 85, 37, title)
    if active == "none":
        text(ax, 45.5, 37, "No embedding-alignment loss", size=15, weight="bold", ha="center")
        text(ax, 45.5, 29, "Alignment = 0; SIGReg = 0.\nThe allocated projector is unused.",
             size=12, color=COLORS["muted"], ha="center")
        return
    box(ax, 6, 35, 17, 11, "Pooled slots", "A and all Bⱼ\nfrom panel 01", theme="teal", body_size=10)
    if active == "centroid":
        box(ax, 27, 35, 23, 11, "Projector p", "64 → 128 → 64\nGELU; shared per slot", theme="purple", body_size=10)
        box(ax, 54, 35, 31, 11, "Projected centroid", "z = {p(A), p(B₁)…p(Bₖ)}\nμ = mean of K + 1 views\nL_align = mean (z − μ)²", theme="purple", body_size=10.1)
        arrow(ax, (23, 40.5), (27, 40.5))
        arrow(ax, (50, 40.5), (54, 40.5), color=COLORS["purple"])
        box(ax, 6, 24, 79, 8, "SIGReg of projected slots", "L_sig = mean over views and slots of SIGReg(z[:, slot, :])\nEach call regularizes across the 32 patients in the batch.",
            theme="purple", title_size=10.7, body_size=10.2)
        arrow(ax, (38.5, 35), (38.5, 32), color=COLORS["purple"])
    else:
        box(ax, 27, 35, 24, 11, "Predictor f", "LayerNorm\n64 → 128 → 64; GELU", theme="purple", body_size=10)
        box(ax, 56, 35, 29, 11, "Native-slot alignment", "q = f(A)\nL_align = meanⱼ MSE(q, Bⱼ)\nBⱼ is trainable", theme="purple", body_size=10.1)
        arrow(ax, (23, 40.5), (27, 40.5))
        text(ax, 25, 42.6, "A", size=9, ha="center", color=COLORS["teal"])
        arrow(ax, (51, 40.5), (56, 40.5), color=COLORS["purple"])
        route(ax, [(14.5, 46), (14.5, 48), (70.5, 48), (70.5, 46)], color=COLORS["teal"], lw=1.1)
        text(ax, 45, 47.9, "all Bⱼ", size=8.5, ha="center", va="bottom", color=COLORS["teal"])
        box(ax, 6, 24, 79, 8, "SIGReg of native / predicted slots", "L_sig = [r(A) + r(q) + meanⱼ r(Bⱼ)] / 3\nr(Z) = mean_slot SIGReg(Z[:, slot, :]); across 32 patients", theme="purple", title_size=10.7, body_size=10.2)
        arrow(ax, (39, 35), (39, 32), color=COLORS["purple"])
    text(ax, 45.5, 20, "JEPA contribution = 0.95 L_align + 0.05 L_sig", size=11.3,
         color=COLORS["purple"], weight="bold", ha="center")


def reconstruction_panel(ax, arm):
    active = arm["active_decoder"]
    title = "03  Expression reconstruction · symmetric" if active != "none" else "03  Expression branch · inactive"
    panel(ax, 91, 17, 86, 37, title)
    if active == "none":
        text(ax, 134, 37, "No expression-reconstruction loss", size=15, weight="bold", ha="center")
        text(ax, 134, 29, "The J implementation instantiates no decoder.\nOnly the projected JEPA branch is active.",
             size=12, color=COLORS["muted"], ha="center")
        return
    dual = arm["encoders"] == "dual"
    for y, source, output, embed in [(37, "A", "T_j", "E_C" if dual else "E"),
                                      (27, "Bⱼ", "C", "E_T" if dual else "E")]:
        out_label = "Tⱼ" if output == "T_j" else "C"
        if active == "mlp":
            box(ax, 94, y, 12, 8, source, "1 × 64", theme="teal", title_size=11, body_size=10)
            box(ax, 110, y, 32, 8, f"Decode expression for {out_label}",
                f"Repeat slot + {embed}({out_label} IDs); concat 64 + 64\nMLP: 128 → 128 → 1; GELU", theme="amber", title_size=10.5, body_size=10)
            box(ax, 148, y, 26, 8, "Expression MSE", f"Prediction vs true x_{out_label}\nTruth is a loss reference", theme="red", title_size=10.5, body_size=10)
            arrow(ax, (106, y + 4), (110, y + 4), color=COLORS["teal"])
            arrow(ax, (142, y + 4), (148, y + 4), color=COLORS["amber"])
        else:
            box(ax, 94, y, 8, 8, source, f"{arm['slots']} × 64", theme="teal", title_size=11, body_size=9.8)
            source_label = "A" if source == "A" else "Bⱼ"
            box(ax, 106, y, 27, 8, "Gene-ID query attention", f"Q = E({out_label} IDs); K = V = {source_label}\n4 heads; all {arm['slots']} slots; dropout = 0", theme="purple", title_size=10.4, body_size=9.8)
            box(ax, 137, y, 20, 8, "Expression MLP", "Concat attn + gene ID\n128 → 128 → 1; GELU", theme="amber", title_size=10.1, body_size=9.8)
            box(ax, 161, y, 13, 8, "MSE", f"Prediction\nvs true x_{out_label}", theme="red", title_size=10.5, body_size=9.6)
            for left, right, color in [(102, 106, "teal"), (133, 137, "purple"), (157, 161, "amber")]:
                arrow(ax, (left, y + 4), (right, y + 4), color=COLORS[color])
    text(ax, 134, 23, r"$L_{\mathrm{expr}} = \mathrm{mean}_{j}\,\frac{1}{2}[\mathrm{MSE}(\hat{x}_{T_j},x_{T_j}) + \mathrm{MSE}(\hat{x}_{C,j},x_C)]$",
         size=12, color=COLORS["red"], ha="center")
    text(ax, 134, 19.4, "Shared decoder in both directions; output queries contain gene IDs only.",
         size=10.1, ha="center", color=COLORS["muted"])


def model_figure(arm_id, arm, cfg):
    fig, ax = canvas()
    text(ax, 3, 118, arm_id, size=30, weight="bold", color=COLORS["blue"])
    text(ax, 3, 112.1, TITLES[arm_id], size=17.2, weight="bold")
    badge(ax, 3, "Gene views", f"{arm['context_genes']:,} context / {arm['target_genes']:,} target")
    badge(ax, 47, "Encoder parameters", "Two independent sets" if arm["encoders"] == "dual" else "One shared set")
    badge(ax, 91, "Target views", f"K = {arm['target_views']} · {arm['target_views'] + 1} total views", theme="purple")
    badge(ax, 135, "PMA slots per view", f"S = {arm['slots']} · one PMA module / encoder", theme="teal")

    panel(ax, 3, 57, 174, 40, "01  Encode random gene views of the same patient")
    box(ax, 6, 68, 28, 16, "Expression profile", "19,205 genes\nNormalized log1p(TPM)\nRandom gene-view masks", theme="blue", body_size=11.1)
    route(ax, [(34, 76), (38, 76), (38, 84.5), (42, 84.5)])
    route(ax, [(34, 76), (38, 76), (38, 67.5), (42, 67.5)])
    dual = arm["encoders"] == "dual"
    for y, is_context in [(78, True), (61, False)]:
        label, count = ("Context C", arm["context_genes"]) if is_context else ("Target Tⱼ", arm["target_genes"])
        tag = "θ_C" if is_context else "θ_T"
        if not dual:
            tag = "θ"
        views = "1 view" if is_context else ("j = 1" if arm['target_views'] == 1 else f"j = 1…{arm['target_views']}")
        box(ax, 42, y, 23, 13, label, f"{views} · {count:,} genes\nIDs + expressions", theme="blue", body_size=10.6)
        box(ax, 71, y, 28, 13, f"Tokenize · {tag}", "Gene ID → 64 + value → 64\nLayerNorm of the sum", theme="blue", body_size=10.6)
        token_name = "H_C" if is_context else "H_Tⱼ"
        token_count = "G_C" if is_context else "G_T"
        box(ax, 105, y, 29, 13, f"4 × ISAB · {tag}", f"128 inducing tokens / block\n4 attention heads\n{token_name} [{token_count} × 64]", theme="blue", body_size=10.4)
        pool_name = "A" if is_context else "Bⱼ"
        box(ax, 141, y, 32, 13, f"PMA · {tag}", f"S = {arm['slots']} learned seed queries\n{pool_name} [{arm['slots']} × 64] pooled slots", theme="teal", body_size=10.7)
        for left, right in [(65, 71), (99, 105), (134, 141)]:
            arrow(ax, (left, y + 6.5), (right, y + 6.5))
    if dual:
        weight_note = "θ_C and θ_T: cloned at step 0, then independent. Both train; no stop-gradient or EMA."
    else:
        weight_note = "Both rows use the SAME θ: gene embeddings, value projection, ISAB blocks and PMA."
    text(ax, 71, 75.7, weight_note, size=10.6, color=COLORS["muted"])
    overlap = "C ∩ Tⱼ = ∅ (disjoint)" if arm["disjoint"] else "Targets sampled independently; C–T overlap is allowed"
    target_note = "; targets may overlap each other" if arm["target_views"] > 1 else ""
    text(ax, 6, 59, overlap + target_note + ".", size=10, color=COLORS["muted"])

    alignment_panel(ax, arm)
    reconstruction_panel(ax, arm)
    loss_text = {
        "expression": "Total loss = L_expr",
        "jepa": "Total loss = 0.95 L_align + 0.05 L_sig",
        "combined": "Total loss = L_expr + 0.95 L_align + 0.05 L_sig",
    }[arm["loss"]]
    ax.add_patch(FancyBboxPatch((3, 6), 174, 8, boxstyle="round,pad=0,rounding_size=.9",
                               facecolor=COLORS["ink"], edgecolor="none"))
    text(ax, 90, 10, loss_text, size=17, color="white", weight="bold", ha="center")
    text(ax, 3, 2.7, "Probes: full-profile contextual tokens before PMA; context encoder in dual models. Batch dimension omitted in shapes.",
         size=9.9, color=COLORS["muted"])
    text(ax, 177, 2.7, f"FoundationDX pretraining comparisons · {ORDER.index(arm_id) + 1:02d} / {len(ORDER)}", size=9.8, color=COLORS["muted"], ha="right")
    return fig


def overview_figure(specs, cfg):
    fig, ax = canvas()
    text(ax, 3, 117, "The 14 trained models", size=30, weight="bold")
    text(ax, 3, 110.5, "One diagram per model · exact active training graphs · controlled pretraining comparisons", size=16, color=COLORS["muted"])
    columns = ["Model", "Loss", "C / T genes", "C–T overlap", "Encoders", "Target\nviews K", "PMA\nslots S", "Alignment", "Expression decoder"]
    rows = []
    for arm_id in ORDER:
        s = specs[arm_id]
        rows.append([arm_id, {"expression": "Expression", "jepa": "JEPA", "combined": "Combined"}[s["loss"]],
                     f"{s['context_genes']:,} / {s['target_genes']:,}", "Allowed" if not s["disjoint"] else "Disjoint",
                     "Dual" if s["encoders"] == "dual" else "Shared", str(s["target_views"]), str(s["slots"]),
                     {"none": "None", "centroid": "Projected centroid", "predictor": "Native predictor"}[s["active_alignment"]],
                     {"none": "None", "mlp": "Gene-ID + MLP", "query": "Gene-ID query attn + MLP"}[s["active_decoder"]]])
    table = ax.table(cellText=rows, colLabels=columns, cellLoc="left", colLoc="left",
                     colWidths=[.05, .09, .15, .09, .065, .063, .063, .15, .179], bbox=[.018, .335, .964, .51])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#D9E3ED")
        cell.set_linewidth(.5)
        cell.PAD = .065
        if r == 0:
            cell.set_facecolor(COLORS["ink"])
            cell.set_text_props(color="white", weight="bold", fontsize=10.8)
        else:
            cell.set_facecolor("#F0F5FA" if r % 2 else "white")
            cell.set_text_props(color=COLORS["ink"], weight="bold" if c == 0 else "normal")
            if c == 5 and rows[r - 1][5] == "8":
                cell.set_facecolor(COLORS["purple_fill"])
                cell.set_text_props(color=COLORS["purple"], weight="bold")
    panel(ax, 3, 22, 85, 15, "Fixed in every model")
    text(ax, 6, 27.5, "64-dimensional gene tokens · 4 ISAB blocks · 128 inducing tokens / block\n4 attention heads · dropout 0.1 · batch 32 · AdamW, lr 10⁻⁴", size=11.3)
    panel(ax, 91, 22, 86, 15, "Six checkpoints for every model")
    text(ax, 94, 27.5, "0 · 1,800 · 3,600 · 7,200 · 18,000 · 36,000 optimizer steps\n14 × 6 = 84 model–checkpoint combinations", size=11.7)
    text(ax, 3, 17, "K counts target gene views. S counts learned seed queries in one PMA module. These are different axes.", size=13, weight="bold")
    text(ax, 3, 12, "All encoder branches receive gradients. A dual model has two full 4-block encoders, initialized equally and then trained independently.", size=11.5)
    text(ax, 3, 7.5, "Overlap allowed means independent random target masks, not a prescribed overlap percentage. Multi-target views can overlap each other.", size=11.5)
    text(ax, 3, 3, "Source-checked against config.json and the exact build path of each model; shapes in individual diagrams omit the batch dimension.", size=10.5, color=COLORS["muted"])
    return fig


def readout_figure(cfg):
    fig, ax = canvas()
    text(ax, 3, 117, "Encoder details and probe readouts", size=28, weight="bold")
    text(ax, 3, 110.5, "The probes read contextual gene tokens and native matching energies.", size=16, color=COLORS["muted"])
    panel(ax, 3, 72, 174, 30, "Encoder computation for each view")
    box(ax, 7, 77, 30, 18, "Token input", "h₀ = LayerNorm(E(gene ID)\n+ Linear₁→₆₄(expression))\nOne 64-D token per gene", body_size=11)
    box(ax, 45, 77, 65, 18, "One ISAB block · repeat 4 times", "128 learned inducing queries I\nU = MAB(Q = I, K = V = h)\nh′ = MAB(Q = h, K = V = U)\nBoth MABs: 4-head attention + residual / LN + FFN / LN", body_size=10.7)
    box(ax, 120, 77, 51, 18, "Contextual gene tokens H", "Preserve one 64-D token per input gene\nEach token incorporates information from its view\nPMA supplies the pooled matching features", body_size=11)
    arrow(ax, (37, 86), (45, 86))
    arrow(ax, (110, 86), (120, 86))
    panel(ax, 3, 38, 80, 28, "During pretraining")
    box(ax, 7, 43, 25, 16, "PMA", "S learned seed queries\nMAB(Q = seeds, K = V = H)\nOutput: S × 64", theme="teal", body_size=10.2)
    box(ax, 39, 43, 39, 16, "Objective heads", "Pooled slots → alignment / SIGReg\nPooled slots + output gene IDs\n→ expression reconstruction", theme="amber", body_size=11.1)
    route(ax, [(145.5, 77), (145.5, 69), (19.5, 69), (19.5, 59)], color=COLORS["teal"])
    text(ax, 43, 69.5, "Random masked views", size=10.8, va="bottom", color=COLORS["teal"])
    arrow(ax, (32, 51), (39, 51), color=COLORS["teal"])
    panel(ax, 89, 12, 88, 54, "During probing · frozen model in eval mode")
    box(ax, 94, 43, 78, 16, "Balanced pan-cancer cohort", "32 patients in each of 33 TCGA cancers\nRead full-profile gene tokens for Probe 1\nUse paired masks and the native objective for Probe 2", theme="blue", body_size=12)
    route(ax, [(156, 77), (156, 59)], color=COLORS["blue"])
    box(ax, 94, 18, 37, 18, "Probe 1 · gene neighborhoods", "Cosine distance between H rows\n20 nearest annotated gene neighbors\nScore Reactome and KEGG separately\nBalanced 32 unique patients / cancer", theme="purple", title_size=10.8, body_size=10.5)
    box(ax, 135, 18, 37, 18, "Probe 2 · native matching", "Match each patient to self\nOther patients of the same cancer\nPatients from other cancers\nCompare native energies and gaps", theme="purple", title_size=10.8, body_size=10.5)
    route(ax, [(133, 43), (133, 40), (112.5, 40), (112.5, 36)], color=COLORS["purple"])
    route(ax, [(133, 43), (133, 40), (153.5, 40), (153.5, 36)], color=COLORS["purple"])
    text(ax, 5, 27, "Each view has one learned PMA seed.\nIts 64-dimensional output supplies the objective heads.", size=12, color=COLORS["teal"])
    text(ax, 3, 6, "MAB = multihead attention block; ISAB = induced set attention block; PMA = pooling by multihead attention.", size=11.5)
    text(ax, 3, 2.5, "Probe 1 restricts query / candidate genes after full-profile encoding, separately for each eligible pathway collection.", size=11, color=COLORS["muted"])
    return fig


def save(fig, stem, title, description, book):
    fig.savefig(OUT / f"{stem}.svg", format="svg", metadata={"Title": title, "Description": description})
    # Include an accessible image-level description as well as vector text.
    path = OUT / f"{stem}.svg"
    svg = path.read_text()
    end = svg.index(">", svg.index("<svg")) + 1
    svg = svg[:end] + f"\n<title>{html.escape(title)}</title><desc>{html.escape(description)}</desc>" + svg[end:]
    path.write_text(svg)
    fig.savefig(OUT / f"{stem}.png", dpi=160)
    fig.savefig(OUT / f"{stem}.pdf", format="pdf", metadata={"Title": title})
    book.savefig(fig)
    plt.close(fig)


def setting_row(arm_id, s):
    return [arm_id, {"combined": "Combined", "expression": "Expression only", "jepa": "JEPA only"}[s["loss"]],
            f"{s['context_genes']:,} / {s['target_genes']:,}", "Disjoint" if s["disjoint"] else "Allowed",
            "Dual" if s["encoders"] == "dual" else "Shared", str(s["target_views"]), str(s["slots"]),
            {"none": "None", "centroid": "Projected centroid", "predictor": "Native pooled predictor"}[s["active_alignment"]],
            {"none": "None", "mlp": "Gene-ID + MLP", "query": "Gene-ID query attention + MLP"}[s["active_decoder"]]]


def write_markdown(specs, cfg, sources):
    columns = ["Model", "Active loss", "Context / target genes", "C–T overlap", "Encoders", "Target views K", "PMA slots S", "Active alignment", "Active expression decoder"]
    lines = ["# Diagrams of all 14 trained models", "", "[Browse all diagrams](index.html) · [Download the 16-page PDF](all_model_diagrams.pdf) · [Machine-readable diagram specifications](diagram_specs.json)", "",
             "The first PDF page compares all models; the next 14 pages give their active pretraining computation graphs; the final page shows encoder internals and probe readouts. Each model also has an individual SVG, PNG and PDF below. All six requested checkpoints are complete: **0, 1,800, 3,600, 7,200, 18,000 and 36,000 optimizer steps**.", "",
             "![Model-axis overview](overview.svg)", "", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines.extend("| " + " | ".join(setting_row(i, specs[i])) + " |" for i in ORDER)
    lines.extend(["", "## How to read the diagrams", "",
        "**K** counts target gene views: one context plus K targets. **S** counts learned seed queries/output slots in one PMA module. Every model uses S=1. Eight-view models have K=8. All encoders have **four ISAB blocks**, **128 learned inducing tokens per block**, **four attention heads** and **64-dimensional tokens**. An ISAB contains two multihead attention blocks; that does not mean two encoders or two ISAB layers.", "",
        "The two encoder rows are repeated uses of one shared parameter set except in D70/D70-8. In those dual models, the context and target encoders are cloned at step 0 and then trained independently. Each branch contains the full four-block encoder and its own PMA. **Both branches receive gradients; there is no target detach, stop-gradient or EMA.** Every target view uses the same target-branch parameters.", "",
        "Context and target genes are randomly selected within each patient's 19,205-gene expression profile. Disjoint means each target excludes context genes. Additional targets may overlap each other. Overlap allowed means independent target sampling from the whole gene universe, without enforcing a particular overlap fraction. The 70/30 counts are exactly 13,443 context and 5,762 genes per target.", "",
        "Shapes omit the batch dimension (batch size 32). A denotes context PMA slots; B_j denotes target-view j PMA slots. Legacy B/R/J expose their single slot as a squeezed 64-vector; the diagrams use equivalent [1 × 64] notation. Unused, allocated modules are omitted from the active graph: R has an unused projector, and pooled-predictor AxisSSL models also allocate an unused projector. J instantiates no expression decoder.", "",
        "## Exact objectives", "",
        "**Symmetric expression reconstruction:** L_expr = mean_j ½[MSE(decode(A, target IDs), target expressions) + MSE(decode(B_j, context IDs), context expressions)]. Decoder weights are shared across directions and target views. The decoder receives only the output gene identities and source pooled slots; true output expressions serve as the loss reference. In dual models those gene identities come from the **source encoder's** gene-embedding table (E_C for context-to-target, E_T for target-to-context).", "",
        "**Projected centroid alignment:** z = {p(A), p(B_1), …, p(B_K)}, μ = mean across all K+1 views, and L_align = mean((z − μ)²). The shared projector is Linear(64,128) → GELU → Linear(128,64), applied separately to each slot. L_sig averages SIGReg across projected views and slots; each SIGReg call acts across patients. For K=1 this centroid loss equals **one quarter of pairwise projected-embedding MSE**, not direct pairwise MSE.", "",
        "**Native pooled predictor alignment:** q = f(A), with f = LayerNorm(64) → Linear(64,128) → GELU → Linear(128,64). L_align = mean_j MSE(q,B_j), with trainable targets. L_sig = [r(A)+r(q)+mean_j r(B_j)]/3, where r averages per-slot SIGReg across patients. The projector is unused in this recipe; reconstruction uses the original pooled slots.", "",
        "**Total objectives:** R uses L_expr; J uses 0.95 L_align + 0.05 L_sig; all other models use L_expr + 0.95 L_align + 0.05 L_sig. Losses are averaged across target views. SIGReg uses 256 random slices, 17 integration points and t_max=3.0.", "",
        "**PMA/query axis:** PMA is MAB(Q=learned seed queries,K=V=contextual gene tokens). Q1 decodes with multihead attention whose queries are output gene-ID embeddings and whose keys/values are the source PMA slot. Its 64-D output is concatenated with the 64-D gene-ID embedding and passed through the shared Linear(128,128) → GELU → Linear(128,1) expression MLP. Query attention has four heads and dropout 0.", ""])
    for arm_id in ORDER:
        s = specs[arm_id]
        lines.extend([f"## {arm_id} — {TITLES[arm_id]}", "",
                      f"[SVG]({arm_id}.svg) · [PNG]({arm_id}.png) · [PDF]({arm_id}.pdf)", "",
                      f"![Active pretraining graph for {arm_id}]({arm_id}.svg)", "",
                      f"Implementation: `{s['implementation']}`" + (f"; reused arm `{s['legacy']}`." if s.get("legacy") else "."), ""])
    lines.extend(["## Encoder internals and probe readouts", "", "![Encoder internals and probe readouts](encoder_and_probes.svg)", "",
        "Both probes use the frozen balanced TCGA cohort of 32 patients in each of 33 cancers. Probe 1 reads contextual tokens before PMA from the full 19,205-gene expression profile. It retrieves the 20 closest eligible genes by cosine distance for Reactome and KEGG separately. Probe 2 uses the model's native objective across five paired masks to measure energies for the same patient, another patient of the same cancer, and other cancers. Matching energies and gaps weight the 33 cancers equally.", "",
        f"[Probe 1 methods]({PROBE_LINK}probe_01_pathway_neighbors.md) · [Probe 2 methods]({MATCH_LINK}) · [Completed comparison]({BOOK_LINK})", "",
        "## Source checks and regeneration", "", "The generator checks the instantiated class, ISAB block count, inducing-token and PMA-seed shapes, predictor layers, decoder dimensions, query attention and encoder trainability for every arm. Dual parameters are checked to be equal at initialization but stored independently. The model definitions and local source hashes are recorded at redraw. Source SHA-256 hashes and the architecture checks are recorded in `diagram_specs.json`; output hashes are in `manifest.json`.", "", "```bash", "python -B pretraining_comparisons/training/model_diagrams/generate.py", "```", "", "Source files:", ""])
    lines.extend(f"- [{name} ](../../../{name})" for name in sources)
    lines.append("")
    (OUT / "README.md").write_text("\n".join(lines))


def write_html(specs):
    columns = ["Model", "Loss", "C / T genes", "Overlap", "Encoders", "K", "S", "Alignment", "Decoder"]
    head = "".join(f"<th scope='col'>{html.escape(c)}</th>" for c in columns)
    rows = []
    cards = []
    for arm_id in ORDER:
        s = specs[arm_id]
        fields = setting_row(arm_id, s)
        rows.append("<tr>" + f"<th scope='row'><a href='#{arm_id}'>{arm_id}</a></th>" +
                    "".join(f"<td>{html.escape(f)}</td>" for f in fields[1:]) + "</tr>")
        cards.append(f"""<article id="{arm_id}" data-loss="{s['loss']}" data-encoders="{s['encoders']}" data-slots="{s['slots']}" data-views="{s['target_views']}">
<header><h2>{arm_id}</h2><p>{html.escape(TITLES[arm_id])}</p><nav aria-label="Download {arm_id} diagram"><a href="{arm_id}.svg">SVG</a><a href="{arm_id}.png">PNG</a><a href="{arm_id}.pdf">PDF</a></nav></header>
<a href="{arm_id}.svg" title="Open full-size {arm_id} diagram"><img src="{arm_id}.svg" alt="{html.escape(TITLES[arm_id])}. Source-checked training graph for {arm_id}, with gene views, encoder sharing, PMA slots, alignment and reconstruction objectives." loading="lazy" width="1800" height="1240"></a>
</article>""")
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>All 14 FDX model diagrams</title><style>
:root{color-scheme:light;--ink:#18304b;--muted:#52647a;--blue:#1964a1}*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:var(--ink);font:16px/1.6 system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:30px 24px 50px}h1{font-size:clamp(28px,4vw,42px);line-height:1.2;margin:0 0 12px}h2{margin:0;font-size:28px}p{margin:8px 0}a{color:var(--blue)}.intro{max-width:1050px}.links,.filters{display:flex;flex-wrap:wrap;gap:10px;margin:20px 0}.links a,.filters button{border:1px solid #cbd7e4;border-radius:8px;padding:8px 13px;background:white;font:inherit;color:var(--blue);text-decoration:none;cursor:pointer}.filters button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}.note{padding:16px 20px;background:#eaf3fc;border-left:4px solid var(--blue);border-radius:8px;margin:24px 0}.table-scroll{overflow:auto;background:white;border-radius:10px;border:1px solid #dce4ef}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #e3e9f1}thead{background:var(--ink);color:white}tbody tr:nth-child(even){background:#f6f8fc}article{margin-top:28px;background:white;border-radius:12px;border:1px solid #dce4ef;overflow:hidden;scroll-margin-top:20px}article>header{display:flex;align-items:center;flex-wrap:wrap;gap:16px;padding:18px 24px;border-bottom:1px solid #e3e9f1}article>header p{flex:1;min-width:180px;color:var(--muted)}article nav{display:flex;gap:14px}img{display:block;width:100%;height:auto}footer{margin-top:30px;color:var(--muted)}[hidden]{display:none!important}button:focus-visible,a:focus-visible{outline:3px solid #996000;outline-offset:4px}@media print{body{background:white}main{padding:0;max-width:none}.filters,.links{display:none}article{page-break-before:always;break-inside:avoid;border:0;margin:0}article>header{display:none}.table-scroll{overflow:visible}table{font-size:9px}th,td{padding:5px}article[hidden]{display:block!important}}
</style></head><body><main>
<h1>All 14 trained models</h1><p class="intro">A separate, source-checked diagram for every model in the completed FoundationDX pretraining comparisons. Each diagram shows the random gene views, encoder parameters, pooling slots and exact active losses.</p>
<div class="links"><a href="all_model_diagrams.pdf">Download all diagrams · 16-page PDF</a><a href="README.md">Full Markdown methods and diagrams</a><a href="diagram_specs.json">Architecture specifications</a><a href="{BOOK_LINK}">Pretraining comparison report</a></div>
<div class="note"><strong>Two different counts:</strong> K is the number of target gene views; S is the number of learned output slots in one PMA module. Eight-target models have K=8 and S=1. Every encoder has four ISAB blocks; the dual models train both full encoders without stop-gradient.</div>
<div class="table-scroll"><table><thead><tr>__HEAD__</tr></thead><tbody>__ROWS__</tbody></table></div>
<div class="filters" aria-label="Filter diagrams"><button type="button" data-filter="all" aria-pressed="true">All 14 models</button><button type="button" data-filter="loss" aria-pressed="false">Loss axis · B / R / J</button><button type="button" data-filter="multi" aria-pressed="false">Eight target views</button><button type="button" data-filter="dual" aria-pressed="false">Two encoders</button><button type="button" data-filter="query" aria-pressed="false">Query decoder · Q1</button></div>
<p id="count" aria-live="polite">Showing 14 model diagrams. Click a diagram to open its full-size SVG.</p>
__CARDS__
<article id="encoder-and-probes"><header><h2>Encoder internals and probes</h2><p>Pathway neighbors and native matching energies on the balanced pan-cancer cohort.</p><nav aria-label="Download encoder diagram"><a href="encoder_and_probes.svg">SVG</a><a href="encoder_and_probes.png">PNG</a><a href="encoder_and_probes.pdf">PDF</a></nav></header><a href="encoder_and_probes.svg"><img src="encoder_and_probes.svg" alt="Expanded ISAB architecture, PMA pooling, pathway-neighbor retrieval and native patient matching." loading="lazy" width="1800" height="1240"></a></article>
<footer>All models have checkpoints at 0, 1,800, 3,600, 7,200, 18,000 and 36,000 optimizer steps. Architecture checks and source hashes are in <a href="diagram_specs.json">diagram_specs.json</a>. See the <a href="{PROBE_LINK}probe_01_pathway_neighbors.md">Probe 1</a> and <a href="{MATCH_LINK}">Probe 2</a> methods.</footer>
</main><script>
const buttons=[...document.querySelectorAll('button[data-filter]')];const cards=[...document.querySelectorAll('article[data-loss]')];buttons.forEach(button=>button.addEventListener('click',()=>{const f=button.dataset.filter;buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===button)));let n=0;cards.forEach(c=>{const show=f==='all'||f==='loss'&&['B','R','J'].includes(c.id)||f==='multi'&&c.dataset.views==='8'||f==='dual'&&c.dataset.encoders==='dual'||f==='query'&&c.id==='Q1';c.hidden=!show;if(show)n++;});document.getElementById('count').textContent=`Showing ${n} model diagram${n===1?'':'s'}. Click a diagram to open its full-size SVG.`;}));
document.querySelectorAll('table a[href^="#"]').forEach(a=>a.addEventListener('click',()=>buttons.find(b=>b.dataset.filter==='all').click()));
</script></body></html>"""
    page = page.replace("__HEAD__", head).replace("__ROWS__", "".join(rows)).replace("__CARDS__", "\n".join(cards))
    page = page.replace("{BOOK_LINK}", BOOK_LINK).replace("{PROBE_LINK}", PROBE_LINK).replace("{MATCH_LINK}", MATCH_LINK)
    (OUT / "index.html").write_text(page)


def verify_outputs():
    import xml.etree.ElementTree as ET
    from PIL import Image

    for stem in ["overview", *ORDER, "encoder_and_probes"]:
        assert (OUT / f"{stem}.pdf").read_bytes().startswith(b"%PDF-")
        root = ET.parse(OUT / f"{stem}.svg").getroot()
        assert root.tag == "{http://www.w3.org/2000/svg}svg"
        assert root.find("{http://www.w3.org/2000/svg}title") is not None
        assert root.find("{http://www.w3.org/2000/svg}desc") is not None
        with Image.open(OUT / f"{stem}.png") as img:
            assert img.size == (2880, 1984)
            img.verify()
    # Verify every local artifact link from the HTML and Markdown resolves.
    for name in ("index.html", "README.md"):
        contents = (OUT / name).read_text()
        refs = re.findall(r'(?:href|src)="([^"]+)"', contents) if name.endswith("html") else re.findall(r'\]\(([^)]+)\)', contents)
        for ref in refs:
            if ref.startswith("#") or "://" in ref:
                continue
            assert (OUT / ref.split("#")[0]).exists(), (name, ref)
    pdf = (OUT / "all_model_diagrams.pdf").read_bytes()
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == len(ORDER) + 2


def model_sources():
    # The upstream modules resolve their dependencies relative to the historical package layout.
    # Stage only the modules and configs required for CPU model construction.
    result = {}
    packages = {
        "fdx_axis_study": ("__init__.py", "config.json", "models.py", "common.py", "masks.py"),
        "fdx_pretraining_study": ("__init__.py", "common.py", "config.json", "model.py", "engine.py", "masks.py", "data.py"),
        "fdx_probes": ("__init__.py", "common.py"),
        "fdx_attention_study": ("__init__.py", "common.py", "config.json", "model.py", "engine.py", "backbones.py", "pooling/__init__.py", "pooling/model.py"),
        "fdx_1000epoch_lr1e-4": ("vendor/common.py", "vendor/model.py", "vendor/train_core.py"),
    }
    for package, names in packages.items():
        for name in names:
            rel = Path(package) / name
            if package == "fdx_axis_study":
                source = STUDY / name
            elif name == "config.json":
                source = SHARED / "data/historical" / rel
            else:
                source = SHARED / "code" / rel
            result[rel] = source
    return result


def main():
    cfg = json.loads((STUDY / "config.json").read_text())
    inputs = model_sources()
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".model-build-") as work:
        for relative, source in inputs.items():
            dest = Path(work) / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        sys.path.insert(0, work)
        from fdx_axis_study.models import build
        specs = inspect_models(cfg, build)
    sources = {str(p.relative_to(M1000)): digest(p) for p in list(inputs.values()) +
               [METHODS / "probe_01_pathway_neighbors.md", MATCH_METHOD]}
    metadata = {"schema": "fdx_model_architecture_diagrams_v2", "config_sha256": digest(STUDY / "config.json"),
                "source_sha256": sources, "model_order": ORDER, "models": specs,
                "fixed_model_config": cfg["model_config"], "loss_weights": cfg["loss"],
                "checkpoints": cfg["checkpoint_steps"], "validation": {"model_build_device": "cpu",
                "checked_models": len(specs), "encoder_and_head_shapes_checked": True,
                "trainability_checked": True, "dual_initial_values_equal_and_storage_independent": True}}
    (OUT / "diagram_specs.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with PdfPages(OUT / "all_model_diagrams.pdf", metadata={"Title": "All 14 FoundationDX pretraining comparison model diagrams", "Author": "FoundationDX pretraining comparisons", "Subject": "Source-checked pretraining graphs, model axes and probe readouts"}) as book:
        save(overview_figure(specs, cfg), "overview", "All 14 trained FDX models: axis overview", "Comparison table of all model axes, losses and active heads.", book)
        for arm_id in ORDER:
            save(model_figure(arm_id, specs[arm_id], cfg), arm_id, f"{arm_id}: {TITLES[arm_id]}",
                 f"Exact active training graph for {arm_id}: context and target gene views, encoder sharing, PMA slots, JEPA and symmetric expression-reconstruction objectives.", book)
        save(readout_figure(cfg), "encoder_and_probes", "Encoder internals and probe readouts", "Four ISAB blocks, PMA pooling, pathway neighborhoods and native patient matching.", book)
    write_markdown(specs, cfg, sources)
    write_html(specs)
    verify_outputs()
    files = [p for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json"]
    manifest = {"schema": "fdx_model_diagram_artifacts_v1", "models": len(specs), "individual_svg_diagrams": len(specs),
                "pdf_pages": len(specs) + 2, "checks": "passed", "files": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
                for p in sorted(files)}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"models": len(specs), "pdf_pages": len(specs) + 2, "architecture_checks": "passed", "artifact_checks": "passed",
                      "html": str(OUT / "index.html"), "pdf": str(OUT / "all_model_diagrams.pdf"), "markdown": str(OUT / "README.md")}))


if __name__ == "__main__":
    main()
