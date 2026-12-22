"""Final-size type for the main figures, measured from Figure3_v2.pdf.

Use the PDF standard Helvetica faces for the full alphabet. The supplied
Illustrator file embeds just the Myriad Pro glyphs needed for A through F.
"""
from functools import lru_cache
from pathlib import Path
import re
import tempfile

import pymupdf as pdf

REFERENCE = Path(__file__).resolve().parents[1] / "figures/Figure3_v2.pdf"
AXIS, TICK, TITLE, LETTER = 8.5, 7, 9.4, 12
MPL = {"pdf.use14corefonts": True, "font.family": "sans-serif",
       "font.sans-serif": ["Helvetica", "DejaVu Sans"], "font.size": TICK,
       "axes.labelsize": AXIS, "xtick.labelsize": TICK, "ytick.labelsize": TICK}


@lru_cache(maxsize=1)
def letter_font():
    with pdf.open(REFERENCE) as ref:
        xref, = [f[0] for f in ref[0].get_fonts() if f[3].endswith("+MyriadPro-Regular")]
        data = ref.extract_font(xref)[3]
    face = pdf.Font(fontbuffer=data)
    if not all(face.has_glyph(ord(c)) for c in "ABCDEF"):
        raise ValueError(f"{REFERENCE} is missing the A–F labels")
    return data


def letter(page, x, baseline, value):
    page.insert_font(fontname="PanelLetter", fontbuffer=letter_font())
    page.insert_text((x, baseline), value, fontname="PanelLetter", fontsize=LETTER,
                     color=pdf.sRGB_to_pdf(0x231F20))


def format_mpl(fig, *, standalone=False):
    """Apply the same axes and legends to plots created by different analyses."""
    from matplotlib.text import Text
    for artist in fig.findobj(Text):
        artist.set_family("sans-serif")
        # The PDF backend encodes core-font text as WinAnsi. Only minus is
        # outside this encoding in these plots, and is mapped below.
        text = artist.get_text()
        if "?" in text:
            raise ValueError(f"Question mark reserved for PDF minus in {text!r}")
        text.replace("−", "").encode("cp1252")
    for ax in fig.axes:
        ax.tick_params(labelsize=TICK)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set(size=AXIS, weight="normal")
        if standalone:
            for loc in ("left", "center", "right"):
                if title := ax.get_title(loc=loc):
                    ax.set_title(title, loc=loc, fontsize=TITLE, weight="bold")
            for item in ax.texts:
                item.set(size=TICK, weight="normal")
    for legend in [*fig.legends, *(ax.get_legend() for ax in fig.axes if ax.get_legend())]:
        for item in legend.get_texts():
            item.set(size=TICK, weight="normal")
    if standalone:
        for item in fig.texts:
            heading = item.get_fontsize() >= 12
            item.set(size=TITLE if heading else TICK, weight="bold" if heading else "normal")


def fix_minus(page):
    # Matplotlib emits '?' for U+2212. Use the actual Helvetica minus glyph.
    for xref, _, _, face, *_ in page.get_fonts():
        if face in ("Helvetica", "Helvetica-Bold"):
            page.parent.xref_set_key(xref, "Encoding",
                "<< /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [63 /minus] >>")


def r_type(page, *, comparison):
    # R's PDF device maps hyphens to minus signs. Reserve the en dash for
    # mathematical minus in the comparison table and retain ordinary hyphens.
    for xref, _, _, face, *_ in page.get_fonts():
        if face in ("Helvetica", "Helvetica-Bold"):
            page.parent.xref_set_key(xref, "Encoding", (
                "<< /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [150 /minus] >>"
                if comparison else "/WinAnsiEncoding"))
    # R rounds PDF text sizes to whole points. Restore the requested fractions
    # in the text matrix only, preserving the existing graphics coordinates.
    weights = {name: face for _, _, _, face, name, *_ in page.get_fonts()}
    def point_size(match):
        face, matrix = match.groups()
        a, b, c, d = (float(value) for value in matrix.split())
        rounded = max(abs(a), abs(b))
        size = {6: 6.3, 8: AXIS, 9: TITLE if weights[face.decode()] == "Helvetica-Bold" else AXIS}.get(rounded)
        if size is None:
            return match.group()
        transform = " ".join(f"{n * size / rounded:g}" for n in (a, b, c, d))
        return b"/" + face + b" 1 Tf " + transform.encode()
    for xref in page.get_contents():
        stream = page.parent.xref_stream(xref)
        stream = re.sub(rb"/(F[0-9]+) 1 Tf ((?:-?[0-9.]+ ){3}-?[0-9.]+)(?= )", point_size, stream)
        page.parent.update_stream(xref, stream)


def finish_panel(path, tag, *, mpl=False):
    """Replace the leading standalone panel tag at its original baseline."""
    path = Path(path)
    with pdf.open(path) as doc, tempfile.TemporaryDirectory(dir=path.parent) as temp:
        page = doc[0]
        if mpl:
            fix_minus(page)
        word, = [w for w in page.get_text("words") if w[4] == tag and w[0] < 40 and w[1] < 45]
        x, y, x1, y1 = word[:4]
        page.add_redact_annot((x + 1, y + 2, x1 - 1, y1 - 2), fill=False)
        page.apply_redactions(images=pdf.PDF_REDACT_IMAGE_NONE, graphics=pdf.PDF_REDACT_LINE_ART_NONE)
        if not mpl:
            r_type(page, comparison=tag == "E")
        letter(page, x, max(10, (y + y1) / 2 + 3.8), tag)
        output = Path(temp) / path.name
        doc.save(output, garbage=4, deflate=True, no_new_id=True)
        output.replace(path)


def combine_tcga_supplement(auc, cindex, destination):
    """Keep the original fonts and minus signs on S4's two comparison pages."""
    # Prepend the Helvetica page so Cairo's transparency group stays intact.
    with pdf.open(auc) as first, pdf.open(cindex) as doc:
        if len(first) != 1 or len(doc) != 1:
            raise ValueError("Expected one page per TCGA metric")
        r_type(first[0], comparison=True)
        doc.insert_pdf(first, start_at=0)
        doc.set_toc([[1, "TD-AUC", 1], [1, "Harrell's C-index", 2]])
        doc.save(destination, garbage=4, deflate=True, no_new_id=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "--supp4":
        combine_tcga_supplement(*sys.argv[2:])
    else:
        finish_panel(*sys.argv[1:])
