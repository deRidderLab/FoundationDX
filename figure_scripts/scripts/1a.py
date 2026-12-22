#!/usr/bin/env python3
"""Render the editable workflow SVG with selectable Helvetica text."""
import argparse
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

from figure_type import letter
import pymupdf

from plot_inputs import DATA, FIGURES, MODE, figure_path

SOURCE = "bulk_expression_workflow.svg"


def render(source, dest):
    # MuPDF draws the paths natively. Set type with the same fonts used for the
    # quantitative panels, matching the SVG anchors in the Illustrator coordinate system.
    svg = ET.parse(source).getroot()
    x0, y0, width, height = map(float, svg.get("viewBox").split())
    labels = []
    for group in svg.findall("{*}g"):
        for label in group.findall("{*}text"):
            labels.append(label)
            group.remove(label)
    faces = {400: "helv", 700: "hebo"}
    fonts = {w: pymupdf.Font(face) for w, face in faces.items()}
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    with pymupdf.open(stream=ET.tostring(svg), filetype="svg") as art:
        content = art.convert_to_pdf()
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        page = doc[0]
        if tuple(page.rect) != (0, 0, width, height) or not labels:
            raise ValueError("Check SVG viewBox, dimensions and workflow labels")
        letter(page, 0, 10.1, "A")
        for label in labels:
            weight = int(label.get("font-weight"))
            x, y = float(label.get("x")) - x0, float(label.get("y")) - y0
            vertical = label.get("transform", "").startswith("rotate(-90 ")
            size = (7 if weight == 700 else 6.3) * width / (182 * 72 / 25.4)
            half = fonts[weight].text_length(label.text, fontsize=size) / 2
            if vertical:
                y += half
            else:
                x -= half
            color = pymupdf.sRGB_to_pdf(int(label.get("fill")[1:], 16))
            page.insert_text((x, y), label.text, fontname=faces[weight],
                             fontsize=size, color=color, rotate=90 if vertical else 0)
        doc.set_metadata({"title": "Figure 1A. Prediction from bulk gene expression"})
        doc.save(dest, garbage=4, deflate=True, no_new_id=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=figure_path("1a"))
    output = parser.parse_args().output.resolve()
    if MODE == "prepare":
        original = FIGURES / "plot_data" / SOURCE
        if (DATA / SOURCE).resolve() != original.resolve():
            shutil.copyfile(original, DATA / SOURCE)
        return
    if output.suffix.lower() != ".pdf":
        parser.error("Choose a PDF output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        render(DATA / SOURCE, staged)
        staged.replace(output)


if __name__ == "__main__":
    main()
