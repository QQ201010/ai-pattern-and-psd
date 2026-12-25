---
name: ai-pattern-rearrange
description: Rebuild a framed floral/repeating .ai artwork (Illustrator, PDF-compatible) at a new canvas size while keeping every decorative element at its original scale and vector detail — nothing is stretched, scaled, or resampled. Also convert a normal JPG/PNG to an AI-compatible file at a chosen PPI (embedded raster version + vector-traced version). Use when the user asks to output an existing bordered AI design in other sizes, rearrange the pattern with motif size unchanged, or turn a JPG/PNG into an editable .ai.
---

# AI Pattern Rearrange

Rebuild one source `.ai` design at a new size so that **every flower, bead and
line keeps its original size**. The output is a new PDF-compatible `.ai` that
opens correctly in Illustrator and stays editable.

## How such a file is actually built

A frame like `FT-Z01` is not "a picture of a frame": it is a few native objects
stacked, and the frame effect comes from a cover, not from clipping.

1. cream sheet rect (1 mm inside the page)
2. black frame line at the page edge (2 mm, 5.669 pt)
3. cream art rectangle (inset 171.9 pt from the page edge)
4. **one tiling pattern** (`/P0`) painted over the whole art rectangle
5. a rich-black rounded ring (3.32 mm wide, corner radius 3.32 mm) drawn just
   outside the art rectangle — this is the heavy inner frame, not a stroke
6. ~1200 individual bead motifs along the margin, on a 23.53 pt lattice
7. a cream cover rectangle inset ~250.7 / 237.9 pt from the art rectangle
   → this is what turns the pattern into a *band* and leaves a 9.3 pt dark hairline
8. the interior **faint florals**, painted by form `/Fm0` at the source's own
   `ca = 0.7`. `/Fm0` does *not* reuse the band pattern — the form carries its
   own `/P0` (its own content stream and its own matrix), and using the band
   pattern there makes the wash look like a different, denser floral.

No pattern is ever scaled: only rectangle sizes change. That is what makes
1:1 possible.

## Rebuild rules

- Reuse the source's own `/P0` pattern, `/CS0` `/CS1` colour spaces and `/GS0`
  graphics state, plus its `/Fm0` form for the interior. Do not redraw the
  pattern: rescaling or re-creating it changes flower sizes.
- Keep the layers in the order above. Reordering silently changes the look (for
  example, a pattern drawn after the cover fills the interior again).
- **Anchor the pattern phase to the frame, not to the page.** A tiling pattern
  is anchored to the page, so a new canvas height silently shows a different
  slice of florals and the piece "no longer looks like the original". Fix it by
  sliding the pattern's `/Matrix` translation by `dy = newHeight − sourceHeight`
  (the art rectangle sits at a constant inset, so `dx = 0`). Every size then
  shows the source's florals as seen from the frame's top-left corner — a crop
  of the original, never a re-arrangement. Pattern `/Matrix` translation *does*
  take effect on renderers; keep the scale entries untouched.
- The heavy inner frame must be a **ring** (outer rounded rect + inner rect,
  `f*` even-odd fill). Filling a single rounded rect paints the whole interior
  black.
- Bead strings are copied verbatim as `q 1 0 0 1 tx ty cm … Q` path blocks and
  **composed per edge**: each of the four corners gets the source's own corner
  group, and the straight run between them is re-spaced so a whole number of
  beads lands exactly on the far corner group (`step = span / round(span /
  pitch)`). Never mirror a run back from the far corner and never let a string
  run across a corner — that reads as "stitched", not designed.
- Never use `W n` clipping with a placed form, and never place a copy of the
  whole page and clip it: Illustrator ignores that clip on import and shows
  full-size copies bleeding across the canvas.
- Explicitly tiled form copies (`/TILE Do` at every lattice position) also differ
  from the source, because each form clips its own overflow: the band comes out
  with visible seams. Use the pattern fill instead.

## Run it

```powershell
python "<skill-dir>/scripts/build_frame_ai.py" `
  --source "C:\path\design.ai" `
  --out    "C:\path\design 60x140.ai" `
  --width-mm 600 --height-mm 1400
```

Batch several sizes at once (`--sizes` in **cm**, `WxH` or `W*H`):

```powershell
python "<skill-dir>/scripts/batch_build.py" `
  --source "C:\path\design.ai" --outdir "C:\path\out" `
  --name-prefix "FT-Z01-沐初" --sizes "60x140,65x120,70x70"
```

## Raster JPG/PNG → AI (300 PPI)

Turn a normal JPG/PNG into an Illustrator-compatible `.ai`. Two outputs per
request (`--mode both`):

- **embed** — the raster is resampled to the target PPI and embedded in the AI
  page, contained (aspect kept, no stretch) and centered. Faithful to the
  original; the image stays movable/croppable in Illustrator.
- **trace** — the image is vector-traced (vtracer) to editable SVG paths,
  written into a second AI-compatible PDF as vector paths. Editable and
  lossless on zoom; complex photo texture is simplified, so the wash/detail
  will be coarser than the embed version.

```powershell
python "<skill-dir>/scripts/image_to_ai.py" `
  --input "C:\path\photo.jpg" --out "C:\path\photo.ai" `
  --width-mm 1800 --height-mm 1400 --ppi 300 --mode both
```

- `--width-mm / --height-mm` are the finished physical page size (mm); the
  embed raster is sized to `physical_in × ppi`, so the embedded resolution
  equals the requested PPI.
- Trace output is saved next to `--out` as `<stem>-trace.ai` (its SVG
  intermediate is `<stem>-trace.svg`).
- Large physical sizes at 300 PPI produce very high pixel counts in the embed
  version; confirm the target size before rendering.
- Dependencies: `pikepdf`, `pypdfium2` (preview), `Pillow`, `numpy`,
  `reportlab` (embed), `vtracer` (trace).

## Check the result

1. Artboard equals the requested size (error < 0.5 pt).
2. Render with pypdfium2 and confirm four things: black frame line at all four
   edges, dark band florals, light interior, bead strings along the margin.
3. **Self-test at the source size**: build the same W×H as the source file and
   diff its render against the source render. A faithful reconstruction scores
   ≈ 3–5 mean grey levels. If it scores 20+, the layer stack or the bead strings
   are wrong — do not trust the other sizes until this passes.
4. Compare a corner of the output with the same corner of the source at 1:1 —
   flowers, beads, the faint interior florals and hairlines must line up pixel
   for pixel. Check the faint florals separately: if their flowers read
   smaller/denser than the source, the interior is using the band pattern
   instead of `/Fm0`'s own `/P0`.

## Boundaries

- Never scale the pattern or the beads to force a fit. Only rectangles change size.
- If the pattern / bead lattice cannot be located, the file has a different
  structure — inspect it first, do not guess coordinates.
- Keep the source untouched; always write to a new path.
- Requires `pikepdf`, `pypdfium2` (preview only), `Pillow`, `numpy` and Python
  3.10+. The raster→AI route additionally needs `reportlab` (embed) and
  `vtracer` (trace).
