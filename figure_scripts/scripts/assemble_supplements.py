#!/usr/bin/env python3
"""Build seven single-page A4 supplements without modifying the source figures.

Run with python -B figure_scripts/scripts/assemble_supplements.py from the repository root.
The source panel numbers refer to the original files in figures/ and plot_data/.
"""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import pymupdf as pdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import paper


ART = ROOT / "figures"
DATA = ROOT / "plot_data"
A4 = (210 * 72 / 25.4, 297 * 72 / 25.4)
INK = (0.14, 0.20, 0.24)
NAVY = (0.09, 0.20, 0.31)
GRAY = (0.27, 0.35, 0.41)
ARM_COLORS = [pdf.sRGB_to_pdf(c) for c in (0x216D80, 0x62518B, 0xAC501E)]
SOURCES = ("5", "1_compact", "1", "3", "2", "15", "16", "4", "7", "9", "10", "11", "12")
EXTERNAL_COUNTS = {"Breast": 2, "Colon": 4, "Soft tissue sarcoma": 6, "Melanoma": 7}


# Physical print sizes, in points, independent of how each source was scaled.
TITLE, HEADING, BODY, SMALL = 12, 10, 9, 8
# MuPDF's Helvetica faces are Nimbus Sans. Embed both for consistent Greek
# letters, mathematical signs and arrows on systems without Helvetica.
FONTS = {False: pdf.Font("helv"), True: pdf.Font("hebo")}


def label(page, x, baseline, text, size=BODY, *, bold=False, align="left", color=INK, angle=0):
    face = FONTS[bold]
    missing = {c for c in text if not face.has_glyph(ord(c))}
    if missing:
        raise ValueError(f"Unsupported glyphs {missing} in {text}")
    length = face.text_length(text, fontsize=size)
    offset = length * {"right": 1, "center": 0.5, "left": 0}[align]
    matrix = pdf.Matrix(angle)
    point = pdf.Point(x, baseline) - pdf.Point(offset, 0) * pdf.Matrix(-angle)
    end = point + pdf.Point(length, 0) * pdf.Matrix(-angle)
    bounds = page.rect + (10, 10, -10, -10)
    if point not in bounds or end not in bounds:
        raise ValueError(f"Outside the print area: {text}")
    page.insert_text(point, text, fontname="SupBold" if bold else "SupRegular", fontsize=size,
                     color=color, morph=(point, matrix) if angle else None)


def panel(page, letter, title, x, y):
    label(page, x, y, letter, HEADING, bold=True)
    label(page, x + 15, y, title, HEADING, bold=True, color=NAVY)


def source_labels(src, clip):
    """Read each baseline once, joining math symbols split across PDF fonts."""
    for block in src.get_text("rawdict", clip=clip, flags=0)["blocks"]:
        for line in block["lines"]:
            spans = line["spans"]
            span = spans[0]
            text = "".join(c["c"] for s in spans for c in s["chars"]).strip()
            if not text:
                continue
            # Adjacent tick labels in the retrieval plots can share a PDF line.
            if text == "500 1k":
                chars = [c for c in span["chars"] if not c["c"].isspace()]
                for run in (chars[:3], chars[3:]):
                    box = pdf.Rect(run[0]["bbox"]) | pdf.Rect(run[-1]["bbox"])
                    yield "".join(c["c"] for c in run), box, run[0]["origin"], line["dir"], span
            else:
                yield text, pdf.Rect(line["bbox"]), span["origin"], line["dir"], span


def typeset(page, source, item, scale, shift):
    """Retain label anchors and rotations while assigning sizes by label role."""
    text, box, origin, direction, span = item
    x, y = pdf.Point(origin) * scale + shift
    left, right = box.x0 * scale + shift.x, box.x1 * scale + shift.x
    old = span["size"] * scale
    color = pdf.sRGB_to_pdf(span["color"])
    bold = "Bold" in span["font"]
    size, align = SMALL, "center"
    dx, dy = direction
    angle = -math.degrees(math.atan2(dy, dx))

    if source == "5":
        # Architecture drawing. Captions share a margin, whereas labels inside
        # boxes and mathematical symbols stay centered on the original marks.
        size = HEADING if old > 13 else BODY
        if text == "⋮":
            for j in (-1, 0, 1):
                page.draw_circle(((left + right) / 2, y - 3 + j * 3), .66, fill=color, color=None)
            return
        if old > 13:
            left -= 20 * scale
            align = "left"
        elif text in ("Dropout 0.1", "Sum of three weighted losses"):
            align = "right"
        elif text.startswith("Each view supplies") or any(
                abs(x - anchor) < 1 for anchor in (48, 227, 359, 450, 626, 639, 683)):
            align = "left"
        elif text in ("queries", "keys and values") and not 180 < x < 190:
            align = "left"
    elif source == "1":
        if text in ("Combined loss", "Reconstruction only", "JEPA only"):
            size, align = BODY, "left"
        elif angle:
            size = BODY
        elif "." in text:
            align = "right"
    elif source == "3":
        if bold:
            size, align = HEADING, "left"
        elif text.startswith("Epoch"):
            size, align = BODY, "left"
        elif text.endswith("%"):
            align = "right"
        elif not text.removesuffix("k").isdigit():
            size = BODY
    elif source == "2":
        if bold:
            size, align = BODY, "left"
        elif text in ("Blood", "Sarcoma"):
            # Leave a visible gap over the two narrowest cancer groups.
            gap = -1.5 if text == "Blood" else 1.5
            left, right = left + gap, right + gap
        elif right < 176 and not angle:
            align = "right"
        elif text.startswith("Difference in gain"):
            size = BODY
            y += 2
        elif text.startswith("-"):
            text = "−" + text[1:]
    elif source == "15":
        if "=" in text:
            size, align = BODY, "left"
        elif "AUPRC" in text:
            size = BODY
        elif right < 71:
            align = "right"
    elif source == "16":
        if text in ("Mean pooling", "Trainable attention", "Max pooling", "PMA"):
            bold = True
        elif text == "Mean AUPRC":
            size = BODY
        elif text.startswith("0.") and len(text) == 5:
            size, bold = HEADING, True
        elif right < 455 or text == "Density":
            align = "right"
        elif y > 440:
            y += 1.5
    elif source == "4":
        text = text.replace("∆", "Δ")
        bold = (text.startswith(("FDX", "Favors", "Mean across")) or text in
                ("TD-AUC", "C-index", "Cancer", "N/events") or
                (text.startswith("+") and len(text) == 6))
        if text.startswith("Favors") and y < 100:
            gap = 1.5 if text.endswith("comparator") else -1.5
            left, right = left + gap, right + gap
        elif left < 50:
            align = "left"
        elif text.startswith("Δ"):
            size = BODY
        elif text.startswith("+") and len(text) == 6:
            align = "right"
        elif text.startswith("−0."):
            align = "left"
        elif text.startswith("+0."):
            align = "right"
    else:
        raise ValueError(f"Missing typography rules for {source}")

    if angle:
        # Project the original bounding-box center onto its baseline.
        cx, cy = box.tl + (box.br - box.tl) * .5
        distance = scale * ((cx - origin[0]) * dx + (cy - origin[1]) * dy)
        x, y = x + distance * dx, y + distance * dy
    else:
        x = {"left": left, "center": (left + right) / 2, "right": right}[align]
    shift_baseline = .34 * (size - old)
    label(page, x - dy * shift_baseline, y + dx * shift_baseline, text, size,
          bold=bold, align=align, color=color, angle=angle)


def place(page, source, box, left, top, width, *, number=0, clear_letters=False, isolate=False):
    """Place the original vector artwork and reset the type at final print size."""
    with pdf.open(ART / f"supp{source}.pdf") as doc:
        src = doc[number]
        clip = pdf.Rect(box)
        if clear_letters:
            words = [w for w in src.get_text("words") if w[4] in ("A", "B", "C", "D")]
            if sorted(w[4] for w in words) != list("ABCD"):
                raise ValueError("Unexpected encoder diagram section headings")
            for x0, y0, x1, y1, *_ in words:
                src.add_redact_annot((x0 + 1, y0 + 2, x1 - 1, y1 - 2), fill=False)
            src.apply_redactions(images=pdf.PDF_REDACT_IMAGE_NONE, graphics=pdf.PDF_REDACT_LINE_ART_NONE)
        items = list(source_labels(src, clip))
        if isolate:
            # S2B draws the key and two charts from separate areas of page 2.
            for region in [(0, 0, clip.x0, src.rect.height), (clip.x1, 0, src.rect.width, src.rect.height),
                           (0, 0, src.rect.width, clip.y0), (0, clip.y1, src.rect.width, src.rect.height)]:
                src.add_redact_annot(region, fill=False)
            src.apply_redactions(images=pdf.PDF_REDACT_IMAGE_NONE, graphics=pdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
        src.add_redact_annot(src.rect, fill=False)
        src.apply_redactions(images=pdf.PDF_REDACT_IMAGE_NONE, graphics=pdf.PDF_REDACT_LINE_ART_NONE)
        src.clean_contents()
        scale = width / clip.width
        dest = pdf.Rect(left, top, left + width, top + clip.height * scale)
        if not page.rect.contains(dest) or not src.rect.contains(clip):
            raise ValueError(f"Invalid panel bounds for supp{source} page {number+1}")
        page.show_pdf_page(dest, doc, number, clip=clip)
        for item in items:
            typeset(page, source, item, scale, dest.tl - clip.tl * scale)


def architecture(page):
    left = 22
    width = page.rect.width - 2 * left
    label(page, left + 27 * width / 828, 33, "Architecture of the 128D FoundationDX encoder",
          TITLE, bold=True, color=NAVY)
    place(page, "5", (0, 45, 828, 594), left, 46, width, clear_letters=True)


def objective_curves(page):
    """Keep the original vector curves and key from the top row of the objective comparison."""
    with pdf.open(ART / "supp1.pdf") as doc:
        src = doc[1]
        titles = ["A · Probe 1 · Reactome neighbours", "B · Probe 1 · KEGG neighbours"]
        if doc.get_toc()[1][1:] != ["Pretraining objective", 2] or any(
                len(src.search_for(title)) != 1 for title in titles):
            raise ValueError("Expected the two pathway plots on page 2 of supp1.pdf")

    # Stack the plots at their original print scale and align their update axes.
    left = 156
    center = left + 218
    place(page, "1", (73, 41, 451, 59), center - 170, 451.4, 340, number=1, isolate=True)
    for top, x, name in [(474, 23, "Reactome"), (643, 440, "KEGG")]:
        place(page, "1", (x, 97, x + 385, 257), left, top, 385, number=1, isolate=True)
        label(page, 42, top + 76, name, HEADING, bold=True, color=NAVY)
    label(page, center, 819, "Pretraining optimizer updates", 9, align="center")


def choices(page):
    """Reflow the compact table from the same checked comparisons as the standalone plot."""
    import supp1_compact as compact
    plot = compact.comparison_module()
    inputs = plot.checked_inputs((DATA / plot.TABLE).read_bytes(), json.loads((DATA / plot.LAYOUT).read_text()))
    rows = compact.comparisons(*inputs, (DATA / compact.ORDERING).read_text(encoding="utf-8"))
    plum, lavender, teal, orange, rule = [
        pdf.sRGB_to_pdf(int(value[1:], 16)) for value in
        (compact.PLUM, compact.LAVENDER, compact.TEAL, compact.ORANGE, compact.RULE)]
    x0, x1, x2, x3, x4, x5, x6, end = 24, 93, 166, 244, 345, 418, 491, page.rect.width - 24
    top, bottom = 79, 359
    dy = (bottom - top) / sum(map(len, rows.values()))
    metrics = [(x4, x5, "Reactome", .30, 3), (x5, x6, "KEGG", .30, 3),
               (x6, end, "Δ ordered (pp)", 12, 2)]

    def cell(left, right, center, text, *, color=NAVY, bold=False):
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if FONTS[bold].text_length(line, fontsize=SMALL) > right - left - 2:
                raise ValueError(f"Text exceeds the pretraining cell width: {line}")
            label(page, left, center + 2.7 + 9.5 * (i - (len(lines) - 1) / 2),
                  line, SMALL, color=color, bold=bold)

    def rule_at(left, right, y):
        page.draw_line((left, y), (right, y), color=rule, width=.6)

    page.draw_rect((x1, 49, x2, bottom), color=None, fill=lavender)
    for left, right, name in [(x0, x1, "Design choice"), (x1 + 4, x2, "Tested setting"),
                              (x2 + 4, x3, "Alternative"), (x3 + 3, x4, "Settings held fixed")]:
        cell(left, right, 69, name, bold=True, color=plum if name == "Tested setting" else NAVY)
    for left, right, title in ((x4, x6, "Δ excess pathway matches (top 20)"), (x6, end, "Patient matching")):
        label(page, (left + right) / 2, 55, title, SMALL, bold=True, align="center", color=NAVY)
        rule_at(left + 3, right - 3, 60)
    for left, right, name, limit, _ in metrics:
        label(page, (left + right) / 2, 71.7, name, SMALL, bold=True, align="center", color=NAVY)
        page.draw_line((left, 49 if left == x6 else top), (left, bottom), color=rule, width=.5)
        for t, align in ((-1, "left"), (0, "center"), (1, "right")):
            x = (left + right) / 2 + t * ((right - left) / 2 - 4)
            digits = 0 if limit == 12 else 2
            text = f"{t * limit:+.{digits}f}".replace("-", "−") if t else "0"
            page.draw_line((x, bottom), (x, bottom + 3), color=rule, width=.6)
            label(page, x, bottom + 12, text, SMALL, align=align, color=GRAY)

    y = top
    for axis, group in rows.items():
        rule_at(x0, end, y)
        cell(x0, x1, y + len(group) * dy / 2, compact.CHOICES[axis][0], bold=True)
        for field, left, right, color in (("setting", x1 + 4, x2, plum),
                                          ("alternative", x2 + 4, x3, NAVY),
                                          ("background", x3 + 3, x4, GRAY)):
            cursor = y
            for value, items in groupby(group, key=lambda row: getattr(row, field)):
                height = dy * len(list(items))
                if cursor > y:
                    rule_at(left, right - 2, cursor)
                cell(left, right, cursor + height / 2, value, color=color, bold=field == "setting")
                cursor += height
        for i, row in enumerate(group):
            if i:
                rule_at(x4, end, y)
            for (left, right, _, limit, precision), value in zip(metrics, row.differences, strict=True):
                if abs(value) > limit:
                    raise ValueError(f"Difference outside the plotted range for {axis}")
                mid, zero = y + dy / 2, (left + right) / 2
                x = zero + value / limit * ((right - left) / 2 - 4)
                page.draw_line((zero, y), (zero, y + dy), color=(.64, .70, .76), width=.55)
                if value:
                    page.draw_rect((min(zero, x), mid - 4, max(zero, x), mid + 4),
                                   color=None, fill=teal if value > 0 else orange)
                text = f"{value:+.{precision}f}" if value else f"{value:.{precision}f}"
                if left == x6 and row.energy == compact.NATIVE:
                    text += "*"
                label(page, zero - 3 if value >= 0 else zero + 3, mid + 2.7, text.replace("-", "−"),
                      SMALL, align="right" if value >= 0 else "left", color=NAVY)
            y += dy
    rule_at(x0, end, bottom)
    for x, color, desc in ((x0, lavender, "FoundationDX setting"), (122, teal, "Higher with tested setting"),
                           (234, orange, "Higher with alternative")):
        page.draw_rect((x, 381, x + 7, 388), color=None, fill=color)
        label(page, x + 10, 387, desc, SMALL)
    label(page, x0, 401, "Δ = tested setting − alternative", SMALL, bold=True, color=plum)
    label(page, x0, 416, "* Starred values use each model’s original matching energy. All other values use centroid alignment alone.",
          SMALL, color=GRAY)
    label(page, 429, 387, "Energy order", SMALL, bold=True, color=plum)
    for i, name in enumerate(("Same patient", "< other patients with the same cancer", "< patients with other cancers")):
        label(page, 429, 397 + i * 10, name, SMALL)


def pretraining(page):
    panel(page, "A", "Pretraining choices for the FoundationDX encoder", 25, 36)
    label(page, A4[0] - 25, 36, "36,000 updates", 9, bold=True, align="right", color=GRAY)
    choices(page)
    panel(page, "B", "Pathway neighbors by pretraining objective", 25, 445)
    objective_curves(page)


def pathways(page):
    panel(page, "A", "Gene partner retrieval before and after pretraining", 31, 33)
    place(page, "3", (23, 30, 591, 262), (page.rect.width - 530) / 2, 43, 530)
    panel(page, "B", "Pathway neighborhood gains across cancers", 31, 289)
    place(page, "2", (42, 63, 975, 385), 31, 302, page.rect.width - 62)


def mutations(page):
    panel(page, "A", "TCGA mutation prediction from raw expression", 31, 46)
    panel(page, "B", "Pooling heads on the FoundationDX encoder", 435, 46)
    label(page, 31, 66, "Five-fold mean trapezoidal AUPRC for each cancer-mutation task",
          BODY, color=GRAY)
    label(page, 435, 66, "Five-fold mean trapezoidal AUPRC across 100 TCGA cancer-mutation tasks",
          BODY, color=GRAY)
    place(page, "15", (10, 44, 374, 397), 31, 91, 379)
    place(page, "16", (13, 46, 497, 540), 435, 80, 376)


def tcga(page):
    for i, (tag, metric) in enumerate((("A", "Time-dependent AUC"), ("B", "Harrell’s C-index"))):
        y = 41 + 394 * i
        panel(page, tag, f"{metric} for TCGA progression-free survival", 31, y)
        place(page, "4", (0, 17, 515, 331), 30, y + 11, A4[0] - 60, number=i)


def transfer(page):
    """Align the two sets of bars by cancer, and use one physical C-index scale."""
    data = defaultdict(dict)
    for source in ("supp7", "supp9"):
        for r in paper.read_csv(DATA / f"{source}_audit.csv"):
            key = (r["cancer"].replace("\n", " "), int(r["setting"]), r["model"])
            if r["status"] != "ok" or r["test_set"] in data[key]:
                raise ValueError(f"Invalid test result for {key}")
            data[key][r["test_set"]] = float(r["cindex"])

    models = ("Coxnet", "BulkRNABERT", "BulkFormer")
    settings = ("TCGA 5-fold CV", "External without ComBat", "External with ComBat")
    panel(page, "A", "Coxnet, BulkRNABERT and BulkFormer", 110, 39)
    panel(page, "B", "FoundationDX", 641, 39)
    label(page, 26, 87, "Harrell’s C-index", BODY, bold=True)
    plum = pdf.sRGB_to_pdf(0x593B5E)
    fills = [pdf.sRGB_to_pdf(c) for c in (0xEAE2F0, 0xF5F3EF, 0xF5F3EF)]
    step = 55
    for i, (cancer, count) in enumerate((("Colon", 4), ("Soft tissue sarcoma", 6), ("Melanoma", 7))):
        y = 116 + 155 * i
        h = 116

        def score_y(value):
            if not 0.30 <= value <= 0.80:
                raise ValueError(f"C-index outside the shared display range: {value}")
            return y + h * (0.80 - value) / 0.50

        lines = ["Soft tissue", "sarcoma"] if i == 1 else [cancer]
        for j, line in enumerate(lines):
            label(page, 26, y + h/2 + 3 + 12*j - 6*(len(lines)-1), line, BODY, bold=True)
        label(page, 100, y + h + 15, "Mean", 9, align="right", bold=True)
        for t in range(3, 9):
            label(page, 100, score_y(t/10) + 2.8, f"{t/10:.1f}", SMALL, align="right", color=GRAY)
        for setting in (1, 2, 3):
            ref = data[cancer, setting, models[0]]
            if len(ref) != (5 if setting == 1 else count):
                raise ValueError(f"Missing test sets for {cancer} in {setting}")
            for single, names in ((False, models), (True, ("M1000 bilinear",))):
                left = 641 + (setting-1)*step if single else 110 + (setting-1)*(3*step+7)
                right = left + step*len(names)
                page.draw_rect((left, 57 if not i else y, right, y+h),
                               color=None, fill=fills[setting-1])
                if not i:
                    mid = (left + right) / 2
                    if single:
                        label(page, mid, 78, ("TCGA", "External", "External")[setting-1],
                              9, bold=True, align="center")
                        label(page, mid, 93, ("5-fold CV", "No ComBat", "ComBat")[setting-1],
                              SMALL, align="center")
                    else:
                        label(page, mid, 74, settings[setting-1], BODY, bold=True, align="center")
                        for k, name in enumerate(names):
                            parts = ["BulkRNA", "BERT"] if name == "BulkRNABERT" else [name]
                            for j, part in enumerate(parts):
                                label(page, left + step*(k+.5), 97 + j*10 - 5*(len(parts)-1),
                                      part, SMALL, align="center")
                for t in range(3, 9):
                    cy = score_y(t/10)
                    page.draw_line((left, cy), (right, cy), color=GRAY if t == 5 else (.83, .85, .87),
                                   width=.65, dashes="[3 2] 0" if t == 5 else None)
                for k, model in enumerate(names):
                    scores = data[cancer, setting, model]
                    if scores.keys() != ref.keys():
                        raise ValueError(f"Unmatched test sets for {cancer} / {model}")
                    center = left + step*(k+.5)
                    value = mean(scores.values())
                    page.draw_rect((center-13, score_y(value), center+13, y+h), color=None, fill=plum)
                    for score in scores.values():
                        page.draw_circle((center, score_y(score)), 2.2, color=(.2, .2, .2),
                                         width=.6, fill=(1, 1, 1))
                    label(page, center, y+h+15, f"{value:.4f}", 9, align="center", bold=True)


def marker(page, x, y, arm, scale=1):
    """Nested open symbols keep close scores visible on a single cohort row."""
    color = ARM_COLORS[arm]
    radius = (3.4, 3.15, 1.85)[arm] * scale
    if arm == 0:
        page.draw_circle((x, y), radius, color=color, width=1.0)
    elif arm == 2:
        page.draw_rect((x - radius, y - radius, x + radius, y + radius), color=None, fill=color)
    else:
        points = ((0, -1.12), (1, 0.84), (-1, 0.84))
        page.draw_polyline([(x + radius * u, y + radius * v) for u, v in points],
                           color=color, width=0.95, closePath=True)


def cohort_data(source, model):
    rows = paper.read_csv(DATA / f"{source}_rows.csv")
    cohorts = paper.read_csv(DATA / f"{source}_cohorts.csv")
    info = {(r["cancer"], r["label"]): (r["cohort"], r["n_patients"], r["n_events"])
            for r in cohorts}
    if Counter(k[0] for k in info) != EXTERNAL_COUNTS or len(info) != len(cohorts):
        raise ValueError(f"Invalid cohort coverage in {source}")
    keys = ("m1000", model + "_none", model + "_combat")
    scores = {(r["cancer"], None if r["is_mean"] == "TRUE" else r["label"]):
              [float(r[k]) for k in keys] for r in rows}
    if set(scores) != set(info) | {(c, None) for c in EXTERNAL_COUNTS} or len(scores) != len(rows):
        raise ValueError(f"Invalid cohort or mean rows in {source}")
    return info, scores


def cohort_panels(page):
    """Draw the three external C-index comparisons with a shared cohort axis."""
    specs = (("supp10", "Coxnet", "coxnet", 3, 8),
             ("supp11", "BulkRNABERT", "bulkrnabert", 3, 8),
             ("supp12", "BulkFormer", "bulkformer", 3, 8))
    legend = ("FoundationDX (no ComBat)", "Comparator (no ComBat)", "Comparator (ComBat)")
    tables = [cohort_data(source, model) for source, _, model, *_ in specs]
    info, reference = tables[0]
    for identities, data in tables[1:]:
        if info != identities or any(data[k][0] != reference[k][0] for k in reference):
            raise ValueError("Panels do not have matched cohorts or a shared FoundationDX reference")

    widths = [pdf.get_text_length(name, fontsize=BODY) + 13 for name in legend]
    x = (page.rect.width - sum(widths) - 25 * (len(legend) - 1)) / 2
    for i, (name, width) in enumerate(zip(legend, widths)):
        marker(page, x + 4, 31, i)
        label(page, x + 14, 34, name, BODY)
        x += width + 25

    # As in Fig. 4, the cohort means precede their component studies.
    first, right, gap = 231, page.rect.width - 40, 31
    width = (right - first - (len(specs) - 1) * gap) / len(specs)
    label(page, 33, 72, "External cohort", BODY, bold=True)
    label(page, 184, 72, "N/events", BODY, bold=True, align="center")
    layout = []
    y = 96
    dy = 18.5
    for cancer in EXTERNAL_COUNTS:
        layout.append(((cancer, None), y))
        page.draw_rect((28, y - dy/2, right + 11, y + dy/2), fill=(.869, .922, .942), color=None)
        label(page, 33, y + 3.1, f"{cancer} C-index mean", BODY, bold=True, color=NAVY)
        for key, (_, n, events) in info.items():
            if key[0] != cancer:
                continue
            y += dy
            layout.append((key, y))
            label(page, 39, y + 2.9, key[1], 9)
            label(page, 184, y + 2.9, f"{int(n):,}/{int(events):,}", SMALL, align="center", color=GRAY)
        y += dy + 6
    bottom = layout[-1][1] + dy/2
    for i, ((_, name, _, low, high), (_, scores)) in enumerate(zip(specs, tables)):
        start = first + i * (width + gap)
        panel(page, "ABC"[i], name, start - 4, 72)
        for tick in range(low, high+1):
            x = start + width * (tick - low) / (high - low)
            page.draw_line((x, 87), (x, bottom), color=(.60, .67, .72) if tick == 5 else (.84, .88, .91),
                           dashes="[3 2] 0" if tick == 5 else None, width=0.65)
            label(page, x, bottom + 14, f"{tick/10:.1f}", SMALL, align="center", color=GRAY)
        label(page, start + width/2, bottom + 33, "Harrell’s C-index", 9, align="center")
        for key, cy in layout:
            avg = key[1] is None
            xs = [start + width * (score*10 - low) / (high - low) for score in scores[key]]
            if not all(start <= px <= start + width for px in xs):
                raise ValueError(f"Score outside {name} axis for {key}")
            page.draw_line((min(xs), cy), (max(xs), cy), color=GRAY if avg else (.69, .75, .79),
                           width=1.5 if avg else 1)
            for arm, px in enumerate(xs):
                marker(page, px, cy, arm, 1.26 if avg else 1)


# Use the existing source panel IDs for reproducibility. Only the assembled
# files and their panel letters follow the new manuscript numbering.
FIGURES = (
    ("encoder architecture", True, architecture),
    ("pretraining choices and objectives", False, pretraining),
    ("what pretraining adds", True, pathways),
    ("mutation benchmark", True, mutations),
    ("TCGA progression-free survival", False, tcga),
    ("cross-domain survival C-index", True, transfer),
    ("external cohort C-index", True, cohort_panels),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "paper_outputs" / "supp_combined",
                        help="Directory for the rebuilt PDFs (default: paper_outputs/supp_combined)")
    output = parser.parse_args().output.resolve()
    if output in {(ROOT / "supp_combined").resolve(), ART.resolve(), DATA.resolve()}:
        parser.error("Choose a directory separate from the published figures and plotting inputs")
    paper.verify_inputs([f"supp{s}" for s in SOURCES])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as work:
        for n, (name, landscape, draw) in enumerate(FIGURES, 1):
            title = f"Supplementary Figure {n} - {name}"
            width, height = A4[::-1] if landscape else A4
            with pdf.open() as doc:
                page = doc.new_page(width=width, height=height)
                for bold, face in FONTS.items():
                    page.insert_font(fontname="SupBold" if bold else "SupRegular", fontbuffer=face.buffer)
                draw(page)
                page.clean_contents()
                for block in page.get_text("dict", flags=0)["blocks"]:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            if span["font"] not in ("NimbusSans-Regular", "NimbusSans-Bold") or (
                                    round(span["size"], 2) not in (SMALL, BODY, HEADING, TITLE)):
                                raise ValueError(f"Unexpected type in {title}: {span['text']}")
                doc.set_metadata({"title": title})
                doc.save(Path(work) / (title + ".pdf"), garbage=4, deflate=True, no_new_id=True)
        for path in sorted(Path(work).glob("*.pdf")):
            path.replace(output / path.name)
            print(output / path.name)


if __name__ == "__main__":
    main()
