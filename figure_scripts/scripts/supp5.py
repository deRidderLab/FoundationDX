#!/usr/bin/env python3
"""Draw Supplementary Figure 5 from the released 128D FoundationDX encoder configuration."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


FIGURE_ROOT = Path(__file__).resolve().parents[1]
RELEASE = FIGURE_ROOT.parent / "Pretraining/M1000_128D_best_validation_step_558000"
WIDTH, HEIGHT = 828, 594  # PDF points, with the layout origin at the top left.

INK, MUTED, RULE = "#18324D", "#4C6175", "#D5DFE6"
BLUE, LIGHT_BLUE = "#2465A4", "#EDF4FA"
TEAL, LIGHT_TEAL = "#116E69", "#EAF5F2"
OCHRE, LIGHT_OCHRE = "#915524", "#FAF2E6"
WHITE = "#FFFFFF"


def read_release():
    config = json.loads((RELEASE / "config.json").read_text())
    info = json.loads((RELEASE / "MODEL_INFO.json").read_text())
    model, arm = config["model_config"], config["arm_config"]
    if (model["d_model"], model["n_genes"], arm["slots"], arm["target_views"]) != (
        info["embedding_dim"], info["n_genes"], info["pma_slots"], info["target_views"]
    ):
        raise ValueError("The model configuration and release metadata differ")
    # These settings determine the topology drawn below. Other study arms have different graphs.
    expected = {"encoders": "shared", "slots": 1, "alignment": "centroid",
                "decoder": "mlp", "loss": "combined", "disjoint": True}
    if (model["architecture"] != "shared_encoder" or arm["context_genes"] != arm["target_genes"]
            or any(arm[key] != value for key, value in expected.items())):
        raise ValueError("The release does not match the shared FoundationDX encoder architecture")
    return model, arm, config["loss"], info


def label(ax, x, y, value, size=10, *, color=INK, bold=False, align="left"):
    return ax.text(x, y, value, fontsize=size, color=color, ha=align, va="center",
                   fontweight="bold" if bold else "normal", zorder=5)


def section(ax, x, y, letter, title):
    label(ax, x, y, letter, 14.5, color=BLUE, bold=True)
    label(ax, x + 20, y, title, 14.5, bold=True)


def line(ax, points, *, color=RULE, width=0.85):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=width, solid_capstyle="round",
            solid_joinstyle="round", zorder=2)


def arrow(ax, *points, color=MUTED, width=1.1):
    from matplotlib.patches import FancyArrowPatch

    if len(points) > 2:
        line(ax, points[:-1], color=color, width=width)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=8.5,
                                 linewidth=width, color=color, shrinkA=0, shrinkB=0, zorder=3))


def box(ax, x, y, width, height, *, fill, edge, radius=4, lw=0.85):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), width, height,
                                boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2))


def tile(ax, x, y, width, height, color):
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor="none", zorder=2))


def vector(ax, x, y, *, rows=1):
    """Draw a small tensor glyph. Rows distinguish a token matrix from one pooled vector."""
    palette = ("#4F87BA", "#79A4C8", "#B6CEE1", "#6798C0") if rows > 1 else (
        "#AD7844", "#C79B66", "#DDC098", "#B88B57"
    )
    for row in range(rows):
        for column in range(4):
            tile(ax, x + 4.7 * column, y + 4.7 * row, 4, 4, palette[(row + column) % 4])


def draw_encoder(ax, model, arm):
    from matplotlib.patches import Circle

    d, views = model["d_model"], arm["target_views"]
    section(ax, 27, 93, "A", f"One shared encoder for all {1 + views} pretraining views")
    label(ax, 27, 114, f"One tumor, {model['n_genes']:,} genes. Standardize ln(1 + TPM) per gene "
          "using frozen ARCHS4 training-set means and standard deviations.", 10.1, color=MUTED)

    label(ax, 27, 142, "Sample gene sets", 12, bold=True)
    # A schematic subset of columns illustrates the sampler in m1000/masks.py.
    context = {1, 4, 7, 11, 14}
    first_target = {0, 3, 5, 9, 12}
    last_target = {2, 3, 8, 10, 12}
    for y, name, selected, color in [(166, "Context", context, BLUE),
                                     (183, "Target 1", first_target, TEAL),
                                     (207, f"Target {views}", last_target, TEAL)]:
        label(ax, 27, y, name, 9.5)
        for gene in range(16):
            tile(ax, 78 + gene * 5.85, y - 3.75, 4.8, 7.5, color if gene in selected else "#E6EBF0")
    label(ax, 123, 194.5, "⋮", 10, color=MUTED, align="center")
    line(ax, [(175, 166), (180, 166), (180, 207), (175, 207)])
    label(ax, 27, 233, f"{arm['context_genes']:,} genes per view", 10.3, bold=True)
    label(ax, 27, 250, "Targets exclude the context", 9.5, color=MUTED)
    label(ax, 27, 263, "and can share genes with each other.", 9.5, color=MUTED)

    label(ax, 213, 142, "Embed each gene", 12, bold=True)
    line(ax, [(180, 191), (195, 191)], color=MUTED)
    for y, title, detail in ((175, "Gene ID", "Learned lookup"),
                             (215, "Expression", f"Linear 1 → {d}")):
        arrow(ax, (195, 191), (195, y), (212, y))
        box(ax, 213, y - 16, 87, 32, fill=LIGHT_BLUE, edge="#A1BCD3")
        label(ax, 256.5, y - 6, title, 9.8, bold=True, align="center")
        label(ax, 256.5, y + 7, detail, 9.1, color=MUTED, align="center")
    arrow(ax, (300, 175), (316, 175), (329, 188), color=BLUE)
    arrow(ax, (300, 215), (316, 215), (329, 202), color=BLUE)
    ax.add_patch(Circle((335, 195), 7.5, facecolor=WHITE, edgecolor=BLUE, linewidth=1, zorder=3))
    label(ax, 335, 194.5, "+", 11.5, bold=True, color=BLUE, align="center")
    arrow(ax, (343.5, 195), (353.5, 195), color=BLUE)
    box(ax, 355, 182.5, 59, 25, fill=LIGHT_BLUE, edge="#A1BCD3")
    label(ax, 384.5, 195, "LayerNorm", 9.5, align="center")
    label(ax, 213, 248, f"One {d}D input token per gene", 9.7, color=MUTED)

    label(ax, 444, 142, "Contextualize genes", 12, bold=True)
    arrow(ax, (415, 195), (442, 195), color=BLUE)
    for offset in range(model["n_layers"] - 1, -1, -1):
        box(ax, 444 + 3 * offset, 178 - 3 * offset, 133, 39,
            fill=LIGHT_TEAL if offset == 0 else "#F5FAF8", edge="#7AAFA6")
    label(ax, 510.5, 190, "Induced set attention", 10.3, bold=True, align="center")
    label(ax, 510.5, 205, f"ISAB × {model['n_layers']}", 9.5, color=TEAL, align="center")
    label(ax, 444, 233, f"{arm['context_genes']:,} × {d}", 10.6, color=BLUE, bold=True)
    label(ax, 444, 249, "Contextual gene tokens per view", 9.5, color=MUTED)

    label(ax, 640, 142, "Pool each view", 12, bold=True)
    arrow(ax, (587, 195), (609, 195), color=BLUE)
    vector(ax, 614, 188.5, rows=3)
    arrow(ax, (635, 195), (653, 195), color=BLUE)
    label(ax, 686, 162, "1 learned query", 9.7, color=OCHRE, align="center")
    arrow(ax, (686, 170), (686, 181), color=OCHRE)
    box(ax, 655, 182.5, 62, 25, fill=LIGHT_OCHRE, edge="#C7A480")
    label(ax, 686, 195, "PMA", 11.2, color=OCHRE, bold=True, align="center")
    arrow(ax, (718, 195), (751, 195), color=OCHRE)
    vector(ax, 756, 193)
    label(ax, 640, 233, f"1 × {d}", 10.6, color=OCHRE, bold=True)
    label(ax, 640, 249, "One pooled vector per view", 9.5, color=MUTED)
    label(ax, 640, 263, "Pooling by multihead attention", 9.2, color=MUTED)


def draw_attention(ax, model):
    d, inducing, heads = model["d_model"], model["n_inducing"], model["n_heads"]
    section(ax, 27, 302, "B", "Inside one induced set-attention block")
    # m1000/native.py implements MAB(I, X) followed by MAB(X, summaries).
    for center, source, title in ((104, f"{inducing} learned inducing points", "Read gene tokens"),
                                  (306, "Input gene tokens", "Update gene tokens")):
        label(ax, center, 327, source, 10.3, bold=True, align="center")
        arrow(ax, (center, 336), (center, 358.5), color=TEAL)
        label(ax, center + 7, 347.5, "queries", 9, color=TEAL)
        box(ax, center - 61, 360, 122, 29, fill=LIGHT_TEAL, edge="#7AAFA6")
        label(ax, center, 374.5, title, 10.5, color=TEAL, bold=True, align="center")
    arrow(ax, (166, 374.5), (243, 374.5), color=TEAL)
    label(ax, 204, 363.5, f"{inducing} summaries", 8.9, color=TEAL, align="center")
    label(ax, 204, 386, "keys and values", 8.7, color=MUTED, align="center")
    arrow(ax, (104, 412), (104, 390), color=BLUE)
    label(ax, 111, 403, "keys and values", 9, color=MUTED)
    label(ax, 104, 423, "Input gene tokens", 10.3, align="center")
    arrow(ax, (306, 390), (306, 412), color=BLUE)
    label(ax, 306, 423, "Updated gene tokens", 10.3, color=BLUE, bold=True, align="center")

    line(ax, [(27, 445), (390, 445)])
    label(ax, 27, 459, "Inside each attention stage", 10.3, bold=True)
    label(ax, 390, 459, f"Dropout {model['dropout']:g}", 9.7, color=MUTED, align="right")
    label(ax, 27, 475, f"{heads}-head attention ({d // heads}D per head) → residual addition → LayerNorm", 9.7)
    label(ax, 27, 490, f"GELU feed-forward ({d} → {4*d} → {d}) → residual addition → LayerNorm", 9.7)


def draw_objectives(ax, model, arm, loss):
    d = model["d_model"]
    section(ax, 422, 302, "C", "Pretraining objective")
    label(ax, 801, 302, "Sum of three weighted losses", 9.4, color=MUTED, align="right")
    vector(ax, 423, 325)
    label(ax, 448, 327, "Each view supplies an unprojected pooled vector.", 10.2, color=MUTED)

    # The projector and decoder both consume the raw PMA output.
    line(ax, [(431, 333), (431, 468)], color=OCHRE)
    arrow(ax, (431, 367), (451, 367), color=OCHRE)
    arrow(ax, (431, 468), (451, 468), color=OCHRE)
    box(ax, 453, 348, 139, 38, fill=LIGHT_BLUE, edge="#A1BCD3")
    label(ax, 522.5, 359.5, "Shared projector", 10.6, bold=True, align="center")
    label(ax, 522.5, 375, f"{d} → {2*d} → {d}  ·  GELU", 9.4, align="center")
    for y in (347, 395):
        arrow(ax, (593, 367), (607, 367), (607, y), (621, y), color=BLUE)
    label(ax, 627, 347, f"{loss['pooled_weight']:.2f} × Centroid alignment", 10.6, color=BLUE, bold=True)
    label(ax, 627, 363, "Mean squared distance to the tumor’s", 9.4, color=MUTED)
    label(ax, 627, 376, f"mean across {arm['target_views'] + 1} projected views.", 9.4, color=MUTED)
    label(ax, 627, 395, f"{loss['sigreg_weight']:.2f} × SIGReg", 10.6, color=BLUE, bold=True)
    label(ax, 627, 411, "Across patients in each view, match", 9.4, color=MUTED)
    label(ax, 627, 424, "1D projections to a standard normal.", 9.4, color=MUTED)

    label(ax, 522.5, 421, "Opposite-view gene-ID embedding", 9.4, align="center")
    arrow(ax, (522.5, 430), (522.5, 447), color=OCHRE)
    box(ax, 453, 448.5, 139, 39, fill=LIGHT_OCHRE, edge="#C7A480")
    label(ax, 522.5, 460, "Concatenate → decoder", 10.1, color=OCHRE, bold=True, align="center")
    label(ax, 522.5, 476, f"{2*d} → {2*d} → 1  ·  GELU", 9.4, align="center")
    arrow(ax, (593, 468), (607, 468), (607, 453), (621, 453), color=OCHRE)
    label(ax, 627, 453, f"{loss['auxiliary_weight']:.2f} × Reconstruction", 10.6, color=OCHRE, bold=True)
    label(ax, 627, 469, "Expression MSE in both directions,", 9.4, color=MUTED)
    label(ax, 627, 482, "context → target and target → context.", 9.4, color=MUTED)


def draw_inference(ax, model):
    d = model["d_model"]
    tile(ax, 0, 509, WIDTH, HEIGHT - 509, "#F1F6FA")
    line(ax, [(0, 509), (WIDTH, 509)], color="#C6D7E4")
    section(ax, 27, 528, "D", "Frozen representations from a complete tumor profile")
    label(ax, 27, 558, f"{model['n_genes']:,} genes", 11.6, bold=True)
    label(ax, 27, 574, "Standardized expression", 9.5, color=MUTED)
    arrow(ax, (152, 561), (172, 561))
    box(ax, 174, 548, 115, 27, fill=WHITE, edge="#A1BCD3")
    label(ax, 231.5, 561.5, "Shared encoder", 10.4, bold=True, align="center")
    arrow(ax, (290, 561), (316, 561), color=BLUE)
    vector(ax, 321, 554.5, rows=3)
    label(ax, 350, 557, f"{model['n_genes']:,} × {d}", 12.5, color=BLUE, bold=True)
    label(ax, 350, 574, "Contextual gene embeddings", 9.7, color=MUTED)
    arrow(ax, (500, 561), (524, 561), color=BLUE)
    box(ax, 526, 548, 104, 27, fill=WHITE, edge="#C7A480")
    label(ax, 578, 561.5, "One-query PMA", 10.4, color=OCHRE, bold=True, align="center")
    arrow(ax, (631, 561), (653, 561), color=OCHRE)
    vector(ax, 658, 559)
    label(ax, 686, 557, f"{d}D", 12.5, color=OCHRE, bold=True)
    label(ax, 686, 574, "Patient embedding", 9.7, color=MUTED)


def draw():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from plot_inputs import plot_input

    def prepare():
        model, arm, loss, info = read_release()
        return [model, arm, loss, {key: info[key] for key in ("step", "epoch", "parameters")}]

    model, arm, loss, info = plot_input("supp5", prepare)
    fig = Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=144, facecolor=WHITE)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    label(ax, 27, 30, f"Architecture of the {model['d_model']}D FoundationDX encoder", 22.5, bold=True)
    label(ax, WIDTH - 27, 30, "Supplementary Figure 5", 10.5, color=MUTED, align="right")
    label(ax, 27, 55, f"Pretraining checkpoint selected by validation  ·  Epoch {info['epoch']:g}  ·  "
          f"{info['step']:,} updates  ·  {info['parameters']:,} parameters", 11, color=MUTED)
    line(ax, [(27, 72), (WIDTH - 27, 72)])
    draw_encoder(ax, model, arm)
    line(ax, [(27, 280), (WIDTH - 27, 280)])
    draw_attention(ax, model)
    line(ax, [(405, 296), (405, 493)])
    draw_objectives(ax, model, arm, loss)
    draw_inference(ax, model)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGURE_ROOT / "figures/supp5.pdf")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a PDF path")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".supp5-", dir=output.parent) as tmp:
        work = Path(tmp)
        os.environ.setdefault("MPLCONFIGDIR", str(work / "matplotlib"))
        os.environ.setdefault("XDG_CACHE_HOME", str(work / "cache"))
        import matplotlib as mpl

        with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
            fig = draw()
            pdf = work / "supp5.pdf"
            fig.savefig(pdf, format="pdf", metadata={"Title": "Architecture of the 128D FoundationDX encoder",
                                                     "CreationDate": None, "ModDate": None})
            pdf.replace(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
