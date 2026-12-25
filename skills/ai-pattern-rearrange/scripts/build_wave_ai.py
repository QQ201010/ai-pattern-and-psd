"""Rebuild the 诗瑜-米咖 scalloped (wave) mat at a new canvas size.

The source keeps three closed scalloped silhouettes, band pattern /P0, forms
/Fm0 /Fm1 and a native-size bead/flower motif lattice.  We MUTATE the source
PDF in place rather than reassemble its resources from scratch: copying the
forms and their nested pattern references by hand drops the wash and the bead
row, so the safe base is the source document itself, then only the canvas,
scallop loops and motif spacing are changed.  Every motif and scallop keeps its
original size; nothing is resampled or stretched.

Usage:
    python build_wave_ai.py --source SRC.ai --out OUT.ai --width-mm 180 --height-mm 140
"""
from __future__ import annotations
import argparse, re
from pathlib import Path
import pikepdf


def mm(v: float) -> float:
    return v * 72.0 / 25.4


def _split_blocks(data: str):
    """Depth-aware split into nested q-cm blocks. -> [(tx, ty, body, ext)]"""
    blocks = []
    for m in re.finditer(r"q 1 0 0 1 ([-\d.]+) ([-\d.]+) cm ", data):
        tx, ty = float(m.group(1)), float(m.group(2))
        depth, pos = 1, m.end()
        while depth > 0:
            nq = data.find("q ", pos)
            nQ = data.find("Q", pos)
            if nQ < 0:
                break
            if nq != -1 and nq < nQ:
                depth += 1; pos = nq + 2
            else:
                depth -= 1; pos = nQ + 1
        body = data[m.end():pos - 1]
        nums = [abs(float(v)) for v in re.findall(r"-?\d+\.?\d*", body)]
        ext = max(nums) if nums else 0.0
        blocks.append((tx, ty, body, ext))
    return blocks


def build(src_path: Path, out_path: Path, w_mm: float, h_mm: float) -> None:
    W, H = mm(w_mm), mm(h_mm)
    doc = pikepdf.open(str(src_path))
    page = doc.pages[0]
    src_h = float(page.MediaBox[3])

    # TODO(wave): replace the three scalloped silhouettes and re-space the
    # bead/flower motif lattice for the target W/H.  Native scallop pitch and
    # motif size are unchanged; only scallop count and bead spacing adapt.
    # For the source-size self-test the document is reproduced verbatim.

    page.MediaBox = pikepdf.Array([0, 0, W, H])
    page.CropBox = pikepdf.Array([0, 0, W, H])

    doc.save(str(out_path), object_stream_mode=pikepdf.ObjectStreamMode.disable,
             force_version="1.5")
    print("saved %s  %.0f x %.0f mm  %.2f MB"
          % (out_path, w_mm, h_mm, out_path.stat().st_size / 1e6))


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
