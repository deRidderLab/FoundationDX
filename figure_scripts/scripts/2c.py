#!/usr/bin/env python3
"""Render the editable bilinear head and gene contributions at final print size."""

import argparse
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

from matplotlib import font_manager
import pymupdf as pdf

from figure_type import letter
from plot_inputs import DATA, FIGURES, MODE, figure_path


SOURCE = "bilinear_head.svg"
MM = 72 / 25.4
TAG_HEIGHT = 6 * MM


def insert_label(page, label, fonts):
    """Center selectable text at the SVG baseline, including mixed Greek runs."""
    size = float(label.get("font-size"))
    x, y = float(label.get("x")), TAG_HEIGHT + float(label.get("y"))
    color = pdf.sRGB_to_pdf(int(label.get("fill")[1:], 16))
    vertical = label.get("transform", "").startswith("rotate(-90 ")
    runs = []
    for element in (label, *label):
        face = element.get("font-family", label.get("font-family"))
        weight = element.get("font-weight", label.get("font-weight"))
        font = {("Helvetica", "400"): "helv", ("Helvetica", "700"): "hebo",
                ("DejaVu Sans", "400"): "Math"}[face, weight]
        text = element.text
        if not text or not all(fonts[font].has_glyph(ord(ch)) for ch in text):
            raise ValueError(f"Missing glyph in {face} for {text!r}")
        runs.append((font, text, fonts[font].text_length(text, fontsize=size)))
    offset = -sum(width for _, _, width in runs) / 2
    for font, text, width in runs:
        pos = (x, y - offset) if vertical else (x + offset, y)
        page.insert_text(pos, text, fontname=font, fontsize=size, color=color,
                         rotate=90 if vertical else 0)
        offset += width


def render(source, dest):
    svg = ET.parse(source).getroot()
    x0, y0, width, height = map(float, svg.get("viewBox").split())
    if (x0, y0) != (0, 0) or abs(width / MM - 101.5) > .001 or abs(height / MM - 69) > .001:
        raise ValueError("Check the panel 2C viewBox against the Figure 2 assembly")
    labels = []
    for group in svg.findall("{*}g"):
        for label in group.findall("{*}text"):
            if label.get("text-anchor") != "middle":
                raise ValueError("Expected centered text in panel 2C")
            labels.append(label)
            group.remove(label)
    # The canonical SVG uses points in the viewBox and millimetres for its
    # physical size. Render the artwork at 1:1, independently of screen dpi.
    svg.set("width", str(width))
    svg.set("height", str(height))
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    with pdf.open(stream=ET.tostring(svg), filetype="svg") as art:
        content = art.convert_to_pdf()
    fonts = {"helv": pdf.Font("helv"), "hebo": pdf.Font("hebo"),
             "Math": pdf.Font(fontfile=font_manager.findfont("DejaVu Sans", fallback_to_default=False))}
    with pdf.open(stream=content, filetype="pdf") as art, pdf.open() as doc:
        page = doc.new_page(width=width, height=height + TAG_HEIGHT)
        page.show_pdf_page(pdf.Rect(0, TAG_HEIGHT, width, height + TAG_HEIGHT), art)
        page.insert_font(fontname="Math", fontbuffer=fonts["Math"].buffer)
        letter(page, 0, 10.1, "C")
        for label in labels:
            insert_label(page, label, fonts)
        doc.subset_fonts()
        doc.set_metadata({"title": "Figure 2C. Bilinear prediction and gene contributions"})
        doc.save(dest, garbage=4, deflate=True, no_new_id=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=figure_path("2c"))
    dest = parser.parse_args().output.resolve()
    if MODE == "prepare":
        original = FIGURES / "plot_data" / SOURCE
        if (DATA / SOURCE).resolve() != original.resolve():
            shutil.copyfile(original, DATA / SOURCE)
        return
    if dest.suffix.lower() != ".pdf" or dest == (DATA / SOURCE).resolve():
        parser.error("Choose a PDF output distinct from the original artwork")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        render(DATA / SOURCE, staged)
        staged.replace(dest)


if __name__ == "__main__":
    main()
