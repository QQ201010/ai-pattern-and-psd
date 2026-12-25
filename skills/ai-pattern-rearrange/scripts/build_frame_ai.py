"""Rebuild a framed repeating artwork (Illustrator PDF-compatible .ai) at a new
canvas size, keeping every decorative element at its original size.

The file is rebuilt the way Illustrator itself builds it, so the result is a
native, fully editable document -- no clipping, no placed copies, no scaling:

    cream sheet      ->  black 2 mm frame line at the page edge
    cream art rect   ->  dark floral pattern over it
    bead strings     ->  the source's own beads, copied 1:1 along the margin
    cream cover      ->  turns the pattern into a frame band, 9.3 pt dark hairline
    same pattern 70% ->  light florals inside the frame

Only rectangle sizes change.  The pattern is the source's own tiling pattern, so
every flower keeps its exact size and phase; nothing is resampled.

usage:
    build_frame_ai.py --source SRC.ai --out OUT.ai --width-mm 600 --height-mm 1400
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import collections
import math
import re
import statistics
from pathlib import Path

import pikepdf
from pikepdf import Dictionary

# ---------------------------------------------------------------- constants
# measured from the source design, in points
PAPER_CREAM = (0.04, 0.08, 0.11, 0.0)      # sheet, CMYK
COVER_CREAM = (0.0, 0.06, 0.1, 0.0)        # interior fill over the band
DARK_LINE = (0.882, 0.847, 0.824, 0.733)   # art rect / hairline around interior
EDGE_PT = 5.669        # black frame line, 2 mm
PAPER_INSET = 2.835    # sheet starts 1 mm inside the page
INSET_X = 171.888      # page edge -> art rectangle, horizontal
INSET_Y = 171.094      # page edge -> art rectangle, vertical
BAND_X = 250.663       # art rect -> cover line, horizontal
BAND_Y = 237.94        # art rect -> cover line, vertical
INNER_X = 256.9        # cover line -> interior pattern
INNER_Y = 244.1
COVER_W = 9.306        # width of the dark hairline around the interior
ART_FRAME_W = 9.421    # rich-black frame ring just outside the art rect (3.3 mm)
BEAD_NEAR = 200.0      # motifs closer than this to a page edge are bead strings
BEAD_PITCH = 23.53     # native bead spacing (pt)
BEAD_CUT = 200.0       # each corner is copied as a group this big
BEAD_MAX = 40.0
INNER_ALPHA = 0.7    # source's own GS1 alpha for the faint interior wash


def mm(v: float) -> float:
    return v * 72.0 / 25.4


def _r(v: float) -> float:
    return round(v, 3)


def _path_extent(body: str) -> float:
    """largest |coordinate| in a path block -- beads are tiny, page rules are not"""
    nums = [abs(float(v)) for v in re.findall(r"-?\d+\.?\d*", body)]
    return max(nums) if nums else 0.0


def _ring_path(x, y, w, h, ix, iy, iw, ih, r) -> str:
    """Rounded outer rectangle minus the inner rectangle, even-odd filled."""
    inner = "%.3f %.3f m %.3f %.3f l %.3f %.3f l %.3f %.3f l h" % (
        ix, iy, ix + iw, iy, ix + iw, iy + ih, ix, iy + ih)
    return _rounded_rect_path(x, y, w, h, r).replace("h f", "h") + " " + inner + " f*"


def _rounded_rect_path(x, y, w, h, r) -> str:
    """Rounded rectangle as PDF path ops (cubic arcs, k = 0.5523)."""
    k = 0.5523 * r
    pts = []
    pts.append("%.3f %.3f m" % (x + r, y))
    pts.append("%.3f %.3f l" % (x + w - r, y))
    pts.append("%.3f %.3f %.3f %.3f %.3f %.3f c"
               % (x + w - r + k, y, x + w, y + r - k, x + w, y + r))
    pts.append("%.3f %.3f l" % (x + w, y + h - r))
    pts.append("%.3f %.3f %.3f %.3f %.3f %.3f c"
               % (x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h))
    pts.append("%.3f %.3f l" % (x + r, y + h))
    pts.append("%.3f %.3f %.3f %.3f %.3f %.3f c"
               % (x + r - k, y + h, x, y + h - r + k, x, y + h - r))
    pts.append("%.3f %.3f l" % (x, y + r))
    pts.append("%.3f %.3f %.3f %.3f %.3f %.3f c"
               % (x, y + r - k, x + r - k, y, x + r, y))
    pts.append("h f")
    return " ".join(pts)


class Source:
    """Geometry, bead strings and resources of the source page."""

    def __init__(self, path: Path):
        self.pdf = pikepdf.open(path)
        self.page = self.pdf.pages[0]
        self.W = float(self.page.MediaBox[2])
        self.H = float(self.page.MediaBox[3])
        self.blocks = []
        data = self.page.Contents.read_bytes().decode("latin-1")
        for m in re.finditer(r"q 1 0 0 1 ([-\d.]+) ([-\d.]+) cm", data):
            end = data.find("\nQ", m.end())
            if end > 0:
                self.blocks.append((float(m.group(1)), float(m.group(2)),
                                    data[m.end():end]))

    def fm_pattern(self):
        """/Fm0 (the faint interior wash) carries its own /P0 -- its own
        content stream and its own matrix, *not* the band pattern."""
        return self.page.Resources.XObject["/Fm0"].Resources.Pattern["/P0"]

    # ------------------------------------------------------------ bead strings
    def _corner_points(self):
        return (("TL", 0.0, self.H), ("TR", self.W, self.H),
                ("BL", 0.0, 0.0), ("BR", self.W, 0.0))

    def _in_corner(self, tx: float, ty: float) -> bool:
        return any(abs(tx - cx) < BEAD_CUT and abs(ty - cy) < BEAD_CUT
                   for _, cx, cy in self._corner_points())

    def corner_groups(self):
        """-> {corner: [(dx, dy, body)]}  offsets measured inward from the corner

        The source turns the bead chain at each corner with a bent connector
        plus a couple of beads; copying that little group verbatim is the only
        way to keep the corner identical instead of letting two straight
        strings run across each other.
        """
        groups = {name: [] for name, _, _ in self._corner_points()}
        for tx, ty, body in self.blocks:
            for name, cx, cy in self._corner_points():
                if abs(tx - cx) < BEAD_CUT and abs(ty - cy) < BEAD_CUT:
                    # long straight lines living in the corner are page rules,
                    # not beads: they would be the wrong length on a new page
                    if _path_extent(body) < BEAD_MAX:
                        groups[name].append((abs(tx - cx), abs(ty - cy), body))
                    break
        return groups

    def bead_templates(self):
        """-> {(edge, level): (pitch, [positions from the corner], [bodies])}

        Every one of the four edges is read from the source, with positions
        measured from its own nearest corner, so the corner beads sit exactly
        where the design puts them.
        """
        out = collections.defaultdict(list)
        for tx, ty, body in self.blocks:
            if self._in_corner(tx, ty):
                continue                     # corners are copied as their own group
            if tx < BEAD_NEAR:
                key, level, pos = ("L", tx), tx, ty
            elif tx > self.W - BEAD_NEAR:
                key, level, pos = ("R", self.W - tx), self.W - tx, ty
            elif ty < BEAD_NEAR:
                key, level, pos = ("B", ty), ty, tx
            elif ty > self.H - BEAD_NEAR:
                key, level, pos = ("T", self.H - ty), self.H - ty, tx
            else:
                continue
            out[(key[0], round(level))].append((pos, body))

        result = {}
        for (edge, level), items in out.items():
            if len(items) < 20:
                continue
            items.sort()
            d = [round(b[0] - a[0], 2) for a, b in zip(items, items[1:])]
            pitch = statistics.median(d)
            if abs(pitch - BEAD_PITCH) > 0.6:
                continue
            start = items[0][0]
            result[(edge, level)] = (
                pitch,
                [round(p - start, 3) for p, _ in items],
                [b for _, b in items],
            )
        return result


def _beads(templates, corners, W, H, cut, ops):
    """Compose the bead border for THIS canvas, 1:1.

    The four corners are copied straight from the source as a small group of
    blocks measured inward from the corner (that is what makes the corner
    turn: a bent connector plus its beads).  The straight runs are then
    *composed* between the two corner groups of every edge: the native lattice
    is re-spaced by at most a fraction of a percent so a whole number of beads
    lands exactly on the far corner group.  Nothing is mirrored, repeated by
    eye, or run past a corner -- each edge is laid out for its own length.
    """
    spans = {}
    for (edge, _level) in templates:
        span = H if edge in "LR" else W
        low, high = cut, span - cut
        pitch = templates[(edge, _level)][0]
        n = max(1, int(round((high - low) / pitch)))
        spans[edge] = (low, high, n, (high - low) / n)

    for (edge, level), (pitch, offs, bodies) in templates.items():
        low, high, n, step = spans[edge]
        phase = level * 3            # keep the row-to-row jitter of the source
        for k in range(n + 1):
            p = low + k * step
            body = bodies[(k + phase) % len(bodies)]
            if edge == "L":
                x, y = level, p
            elif edge == "R":
                x, y = W - level, p
            elif edge == "B":
                x, y = p, level
            else:
                x, y = p, H - level
            ops.append("q 1 0 0 1 %.4f %.4f cm%s\nQ" % (x, y, body))

    for name, items in corners.items():
        for dx, dy, body in items:
            if name == "TL":
                x, y = dx, H - dy
            elif name == "TR":
                x, y = W - dx, H - dy
            elif name == "BL":
                x, y = dx, dy
            else:
                x, y = W - dx, dy
            ops.append("q 1 0 0 1 %.4f %.4f cm%s\nQ" % (x, y, body))


def build(src_path: Path, out_path: Path, w_mm: float, h_mm: float) -> None:
    W, H = mm(w_mm), mm(h_mm)
    src = Source(src_path)
    X0, Y0 = INSET_X, INSET_Y
    aw, ah = W - 2 * X0, H - 2 * Y0

    doc = pikepdf.new()
    pres = src.page.Resources
    raw_pat = pres.Pattern["/P0"]
    m = [float(v) for v in raw_pat.Matrix]
    bb = [float(v) for v in raw_pat.BBox]
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    stepx, stepy = float(raw_pat.XStep) * m[0], float(raw_pat.YStep) * m[3]
    # The source paints its band with this tiling pattern, anchored at the page
    # origin.  Instead of a pattern fill (whose phase some renderers place
    # differently) the same tile is placed here as explicit, unclipped form
    # copies at exactly those positions -- every renderer draws it the same.
    ox, oy = 0.0, 0.0        # tile grid anchored at the page origin (pattern default)
    cs0 = doc.copy_foreign(pres.ColorSpace["/CS0"])
    cs1 = doc.copy_foreign(pres.ColorSpace["/CS1"])
    gs0 = doc.copy_foreign(pres.ExtGState["/GS0"])
    gs1 = doc.copy_foreign(pres.ExtGState["/GS1"])
    gs_i = Dictionary(Type=pikepdf.Name("/ExtGState"),
                      ca=Decimal(str(INNER_ALPHA)), CA=Decimal(str(INNER_ALPHA)))

    # Pattern phase is tied to the ART RECT, not to the page: the canvas height
    # changes, so the tile is slid up by exactly the height difference.  Every
    # size then shows the same florals as the source, seen from the frame's
    # top-left corner -- a crop of the original layout, never a re-arranged one.
    src_h = float(src.page.MediaBox[3])
    dy = H - src_h
    pattern = doc.copy_foreign(raw_pat)
    pattern["/Resources"] = Dictionary(
        ColorSpace=Dictionary(CS0=cs0),
        ExtGState=Dictionary(GS0=gs0),
    )
    pattern["/Matrix"] = pikepdf.Array([m[0], m[1], m[2], m[3], m[4], m[5] + dy])

    tile = doc.make_stream(
        ("q %.5f 0 0 %.5f 0 0 cm\n" % (m[0], m[3])
         + bytes(raw_pat.read_bytes()).decode("latin-1") + "\nQ").encode("latin-1"))
    tile["/Type"] = pikepdf.Name("/XObject")
    tile["/Subtype"] = pikepdf.Name("/Form")
    tile["/FormType"] = 1
    tile["/BBox"] = pikepdf.Array([bb[0], bb[1], bb[2], bb[3]])
    tile["/Resources"] = Dictionary(
        ColorSpace=Dictionary(CS0=cs0),
        ExtGState=Dictionary(GS0=gs0),
    )

    def tiles(x0, y0, x1, y1):
        """every tile copy whose box touches the given rectangle"""
        out = []
        i0 = int(math.floor((x0 - ox - tw * m[0]) / stepx)) - 1
        i1 = int(math.ceil((x1 - ox) / stepx)) + 1
        j0 = int(math.floor((y0 - oy - th * m[3]) / stepy)) - 1
        j1 = int(math.ceil((y1 - oy) / stepy)) + 1
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                tx, ty = ox + i * stepx, oy + j * stepy
                if tx + tw * m[0] <= x0 or tx >= x1:
                    continue
                if ty + th * m[3] <= y0 or ty >= y1:
                    continue
                out.append("q 1 0 0 1 %.4f %.4f cm /TILE Do Q" % (tx, ty))
        return out

    # interior pattern: the source's own form/group trick, only the rect changes
    fm = doc.copy_foreign(src.page.Resources.XObject["/Fm0"])
    ix0, iy0 = X0 + INNER_X, Y0 + INNER_Y
    ix1, iy1 = X0 + aw - INNER_X, Y0 + ah - INNER_Y
    # A coloured tiling pattern may only be selected from a Pattern colour
    # space -- "/CS1" in the source is exactly that ([/Pattern]).  Selecting
    # the pattern from a CMYK space makes Acrobat/Illustrator refuse the file
    # with "Invalid ColorSpace".
    pat_cs = pikepdf.Array([pikepdf.Name("/Pattern")])
    fm.BBox = pikepdf.Array([ix0, iy0, ix1, iy1])
    fm.write(("/CS0 cs /P0 scn\n/Perceptual ri\n/GS0 gs\n"
              "%.4f %.4f %.4f %.4f re\nf\n"
              % (ix0, iy0, ix1 - ix0, iy1 - iy0)).encode("latin-1"))
    # the interior's faint florals are NOT the band pattern: /Fm0 carries its
    # own /P0 (object with its own content stream, its own matrix), so it is
    # copied from the form's resources -- otherwise the wash looks re-arranged.
    inner_pat = doc.copy_foreign(src.fm_pattern())
    im = [float(v) for v in inner_pat.Matrix]
    inner_pat["/Matrix"] = pikepdf.Array([im[0], im[1], im[2], im[3], im[4], im[5] + dy])
    fm.Resources = Dictionary(ColorSpace=Dictionary(CS0=pat_cs),
                              Pattern=Dictionary(P0=inner_pat),
                              ExtGState=Dictionary(GS0=gs0))

    ops = []
    # 1. cream sheet
    ops.append("q /CS0 cs %.4f %.4f %.4f %.4f scn %.3f %.3f %.3f %.3f re f Q"
               % (*PAPER_CREAM, PAPER_INSET, PAPER_INSET,
                  W - 2 * PAPER_INSET, H - 2 * PAPER_INSET))
    # 2. floral band: exactly the source's construction -- the art rectangle
    #    filled with the source's own tiling pattern (no scaling of a motif,
    #    the pattern repeats at its native size)
    ops.append("q /CS1 cs /P0 scn %.3f %.3f %.3f %.3f re f Q"
               % (X0, Y0, aw, ah))
    # 3. paper cream ring -> trims the tiles back to the art rectangle
    ops.append("q /CS0 cs %.4f %.4f %.4f %.4f scn "
               "0 0 %.3f %.3f re f 0 %.3f %.3f %.3f re f "
               "0 %.3f %.3f %.3f re f %.3f %.3f %.3f %.3f re f Q"
               % (*PAPER_CREAM,
                  W, Y0,
                  Y0 + ah, W, H - (Y0 + ah),
                  Y0, X0, ah,
                  X0 + aw, Y0, W - (X0 + aw), ah))
    # 4. black frame line at the page edge
    e = EDGE_PT
    ops.append("q /CS0 cs 0 0 0 1 scn "
               "%.3f 0 %.3f %.3f re f 0 %.3f %.3f %.3f re f "
               "0 0 %.3f %.3f re f %.3f 0 %.3f %.3f re f Q"
               % (e, W - 2 * e, e, H - e, W, e, e, H, W - e, e, H))
    # 5. rich-black rounded frame ring just outside the art rectangle
    fr = ART_FRAME_W
    ops.append("q /CS0 cs %.4f %.4f %.4f %.4f scn %s Q"
               % (*DARK_LINE,
                  _ring_path(X0 - fr, Y0 - fr, aw + 2 * fr, ah + 2 * fr,
                             X0, Y0, aw, ah, fr)))
    # 6. bead strings along the margin, 1:1 copies of the source beads
    ops.append("/CS0 cs 0 0 0 1 scn")
    _beads(src.bead_templates(), src.corner_groups(), W, H, BEAD_CUT, ops)
    # 6. cream cover -> the pattern becomes a frame band, with a dark hairline
    bx0, by0 = X0 + BAND_X, Y0 + BAND_Y
    bx1, by1 = X0 + aw - BAND_X, Y0 + ah - BAND_Y
    half = COVER_W / 2.0
    ops.append("q /CS0 cs %.4f %.4f %.4f %.4f scn %.3f %.3f %.3f %.3f re f Q"
               % (*COVER_CREAM, bx0 - half, by0 - half,
                  bx1 - bx0 + COVER_W, by1 - by0 + COVER_W))
    ops.append("q /CS0 cs %.4f %.4f %.4f %.4f scn %.3f w %.3f %.3f %.3f %.3f re S Q"
               % (*DARK_LINE, COVER_W, bx0, by0, bx1 - bx0, by1 - by0))
    # 7. the same pattern at 70% over the interior -> light florals
    # alpha picked so the 70 %-style overlay renders as faint as the source
    ops.append("q 0 g 0 G /GSI gs /Fm0 Do Q")

    page = doc.add_blank_page(page_size=(W, H))
    page.Contents = doc.make_stream("\n".join(ops).encode("latin-1"))
    page.Resources = Dictionary(
        ColorSpace=Dictionary(CS0=cs0, CS1=pat_cs),
        ExtGState=Dictionary(GS0=gs0, GS1=gs1, GSI=gs_i),
        XObject=Dictionary(Fm0=fm),
        Pattern=Dictionary(P0=pattern),
    )
    page.MediaBox = pikepdf.Array([0, 0, W, H])
    page.CropBox = pikepdf.Array([0, 0, W, H])

    # no object streams: keeps the file plain PDF 1.5 like the source,
    # which Illustrator imports most reliably
    doc.save(out_path, object_stream_mode=pikepdf.ObjectStreamMode.disable,
             force_version="1.5")   # transparency needs >= 1.4
    print("saved %s  %.0f x %.0f mm  %.2f MB"
          % (out_path, w_mm, h_mm, Path(out_path).stat().st_size / 1e6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width-mm", type=float, required=True)
    ap.add_argument("--height-mm", type=float, required=True)
    a = ap.parse_args()
    build(Path(a.source), Path(a.out), a.width_mm, a.height_mm)


if __name__ == "__main__":
    main()
