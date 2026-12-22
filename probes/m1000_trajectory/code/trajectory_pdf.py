"""Compare the single-page Matplotlib PDF convention used by the registered trajectory figures."""
import hashlib
import re
import zlib


def _pdf_layers(path):
    pdf = path.read_bytes()
    markers = list(re.finditer(rb"(?m)^(\d+) 0 obj\r?\n", pdf))
    content_id = None
    streams = {}
    images = []
    for i, marker in enumerate(markers):
        stop = markers[i + 1].start() if i + 1 < len(markers) else len(pdf)
        obj = pdf[marker.end():stop]
        header, separator, body = obj.partition(b"stream\n")
        if re.search(rb"/Type /Page\b", header):
            if content_id is not None:
                raise ValueError(f"Expected a single-page figure in {path}")
            content_id = re.search(rb"/Contents (\d+) 0 R", header).group(1)
        if separator:
            compressed = body.rsplit(b"\nendstream", 1)[0]
            streams[marker.group(1)] = compressed
            if b"/Subtype /Image" in header:
                images.append(hashlib.sha256(zlib.decompress(compressed)).hexdigest())
    page = zlib.decompress(streams[content_id])
    text_blocks = re.findall(rb"\bBT\s(.*?)\bET\b", page, re.S)
    # Ignore typographic positioning and kerning. Preserve drawn literal glyph strings.
    glyphs = [b"".join(re.findall(rb"\(((?:\\.|[^\\)])*)\)", block, re.S)) for block in text_blocks]
    graphics = re.sub(rb"\bBT\s.*?\bET\b", b"", page, flags=re.S)
    clipped, states, operands, marks = False, [], [], []
    for token in graphics.split():
        if token == b"q":
            states.append(clipped)
        elif token == b"Q":
            clipped = states.pop()
        elif token in (b"W", b"W*"):
            clipped = True
        elif clipped and token in (b"m", b"l", b"c", b"re", b"cm", b"Do"):
            marks.append(b" ".join([*operands, token]))
        if token[:1] in b"0123456789-+./":
            operands.append(token)
        else:
            operands = []
    if not marks or not glyphs or states:
        raise ValueError(f"Unrecognized Matplotlib PDF graphics in {path}")
    return {"clipped_drawing_operations": marks, "embedded_image_streams": images, "text_blocks": glyphs}


def compare_pdf(archived, redraw):
    expected, actual = _pdf_layers(archived), _pdf_layers(redraw)
    for layer in expected:
        if expected[layer] != actual[layer]:
            raise ValueError(f"Redrawn {redraw.name} differs in PDF layer {layer}")
    return {f"matching_pdf_{layer}": len(items) for layer, items in expected.items()}
