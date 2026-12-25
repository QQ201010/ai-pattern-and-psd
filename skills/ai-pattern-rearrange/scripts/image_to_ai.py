"""Convert a normal JPG/PNG into an Illustrator-compatible .ai (PDF) file.

Two outputs per request:
  * embed  : the raster is resampled to the target PPI and embedded in the AI
             document, placed 1:1 on the page, editable/movable in Illustrator.
  * trace  : the image is vector-traced to editable SVG paths, then written
             into a second AI-compatible PDF as vector paths (no raster).

Usage:
    python image_to_ai.py --input in.jpg --out out.ai --width-mm 180 --height-mm 140 \
        --ppi 300 --mode both
"""
from __future__ import annotations
import argparse, re
from pathlib import Path
from PIL import Image

PT_PER_MM = 72.0 / 25.4


def mm_to_pt(mm: float) -> float:
    return mm * PT_PER_MM


def contain_image(im: Image.Image, target_px_w: int, target_px_h: int) -> Image.Image:
    """Resize (contain) to fit the target pixel box, keep aspect, no stretch."""
    iw, ih = im.size
    scale = min(target_px_w / iw, target_px_h / ih)
    nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
    return im.resize((nw, nh), Image.LANCZOS)


def prepare_rgb(im: Image.Image) -> Image.Image:
    """Flatten RGBA onto white; drop alpha for RGB/LA."""
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        alpha = im.getchannel("A")
        bg.paste(im.convert("RGB"), mask=alpha)
        return bg
    return im.convert("RGB")


# ---------------------------------------------------------------- embed version
def build_embed(in_path: Path, out_path: Path, w_mm: float, h_mm: float,
                ppi: int) -> None:
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader

    Wpt, Hpt = mm_to_pt(w_mm), mm_to_pt(h_mm)
    Win, Hin = w_mm / 25.4, h_mm / 25.4
    target_px_w, target_px_h = round(Win * ppi), round(Hin * ppi)

    im = prepare_rgb(Image.open(in_path))
    im = contain_image(im, target_px_w, target_px_h)
    iw, ih = im.size

    # raster -> physical size at the chosen ppi (no stretch, centered)
    dpt_w = iw / ppi * 72.0
    dpt_h = ih / ppi * 72.0
    x = (Wpt - dpt_w) / 2.0
    y = (Hpt - dpt_h) / 2.0

    c = canvas.Canvas(str(out_path), pagesize=(Wpt, Hpt))
    c.setFillColorRGB(1, 1, 1)
    c.rect(0, 0, Wpt, Hpt, fill=1, stroke=0)
    c.drawImage(ImageReader(im), x, y, width=dpt_w, height=dpt_h,
                preserveAspectRatio=True, mask="auto")
    c.showPage()
    c.save()
    print("embed saved %s  %.0f x %.0f mm @ %dppi  raster %dx%d  %.2f MB"
          % (out_path, w_mm, h_mm, ppi, iw, ih, out_path.stat().st_size / 1e6))


# --------------------------------------------------------------- trace version
_NUM = r"-?\d*\.?\d+(?:[eE][-+]?\d+)?"


def _hex_rgb(hexc: str):
    h = hexc.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _parse_d(d: str):
    """Return list of PDF path ops in SVG coordinate space.

    Supports M/L/C/Q/Z and their relative forms.
    """
    tokens = re.findall(r"[MLCQZmlcqz]|" + _NUM, d)
    ops = []
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    cmd = None
    i = 0
    n = len(tokens)

    def read_nums(count):
        nonlocal i
        out = []
        for _ in range(count):
            out.append(float(tokens[i]))
            i += 1
        return out

    while i < n:
        tok = tokens[i]
        if re.match(r"[MLCQZmlcqz]", tok):
            cmd = tok
            i += 1
        if cmd in ("M", "m"):
            x, y = read_nums(2)
            if cmd == "m":
                x += cur[0]; y += cur[1]
            cur = (x, y); start = (x, y)
            ops.append("%.3f %.3f m" % (x, y))
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = read_nums(2)
            if cmd == "l":
                x += cur[0]; y += cur[1]
            cur = (x, y)
            ops.append("%.3f %.3f l" % (x, y))
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = read_nums(6)
            if cmd == "c":
                x1 += cur[0]; y1 += cur[1]; x2 += cur[0]; y2 += cur[1]
                x += cur[0]; y += cur[1]
            cur = (x, y)
            ops.append("%.3f %.3f %.3f %.3f %.3f %.3f c"
                       % (x1, y1, x2, y2, x, y))
        elif cmd in ("Q", "q"):
            x1, y1, x, y = read_nums(4)
            if cmd == "q":
                x1 += cur[0]; y1 += cur[1]; x += cur[0]; y += cur[1]
            cur = (x, y)
            ops.append("%.3f %.3f %.3f %.3f q" % (x1, y1, x, y))
        elif cmd in ("Z", "z"):
            ops.append("h")
            cur = start
    return ops


def _svg_to_paths(svg: str):
    paths = []
    for m in re.finditer(r"<path\b[^>]*>", svg):
        tag = m.group(0)
        d = re.search(r'\bd="([^"]*)"', tag)
        fill = re.search(r'\bfill="([^"]*)"', tag)
        if not d:
            continue
        color = fill.group(1) if fill and fill.group(1).lower() != "none" else "#000000"
        paths.append((d.group(1), color))
    wh = re.search(r'\bwidth="(' + _NUM + r')"[^>]*\bheight="(' + _NUM + r')"', svg)
    svg_w, svg_h = (float(wh.group(1)), float(wh.group(2))) if wh else (1.0, 1.0)
    return paths, svg_w, svg_h


def build_trace(in_path: Path, out_path: Path, w_mm: float, h_mm: float,
                ppi: int) -> None:
    import vtracer
    import pikepdf

    Wpt, Hpt = mm_to_pt(w_mm), mm_to_pt(h_mm)
    svg_path = out_path.with_suffix(".svg")
    vtracer.convert_file(str(in_path), str(svg_path), vtracer.Config())
    svg = svg_path.read_text(encoding="utf-8")
    paths, svg_w, svg_h = _svg_to_paths(svg)

    # contain fit: scale px -> pt, center; PDF y up, SVG y down.
    scale = min(Wpt / svg_w, Hpt / svg_h)
    tx = (Wpt - svg_w * scale) / 2.0
    ty = (Hpt + svg_h * scale) / 2.0

    ops = ["q %.4f 0 0 -%.4f %.4f %.4f cm" % (scale, scale, tx, ty)]
    for d, color in paths:
        r, g, b = _hex_rgb(color)
        ops.append("%.3f %.3f %.3f rg" % (r, g, b))
        ops.extend(_parse_d(d))
        ops.append("f")
    ops.append("Q")

    doc = pikepdf.new()
    page = doc.add_blank_page(page_size=(Wpt, Hpt))
    page.Contents = doc.make_stream("\n".join(ops).encode("latin-1"))
    page.MediaBox = pikepdf.Array([0, 0, Wpt, Hpt])
    page.CropBox = pikepdf.Array([0, 0, Wpt, Hpt])
    doc.save(str(out_path), object_stream_mode=pikepdf.ObjectStreamMode.disable,
             force_version="1.5")
    print("trace saved %s  paths=%d  %.2f MB"
          % (out_path, len(paths), out_path.stat().st_size / 1e6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width-mm", type=float, required=True)
    ap.add_argument("--height-mm", type=float, required=True)
    ap.add_argument("--ppi", type=int, default=300)
    ap.add_argument("--mode", choices=["embed", "trace", "both"], default="both")
    a = ap.parse_args()
    out = Path(a.out)
    if a.mode in ("embed", "both"):
        build_embed(a.input, out, a.width_mm, a.height_mm, a.ppi)
    if a.mode in ("trace", "both"):
        tr = out.with_name(out.stem + "-trace.ai")
        build_trace(a.input, tr, a.width_mm, a.height_mm, a.ppi)


if __name__ == "__main__":
    main()
