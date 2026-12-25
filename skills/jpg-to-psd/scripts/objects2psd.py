"""物体拆分组装器：把一批"单物体白底图"拼成一份多层 PSD。

用法::

    python scripts/objects2psd.py 布局.json
    python scripts/objects2psd.py 布局.json -o 输出.psd --dump-layers

布局 JSON 结构（坐标都是最终画布像素）：:

    {
      "canvas": [1440, 1440],
      "background": "空场景.png",              // 铺满画布的底图（AI 补全的空场景，或原图）
      "layers": [                             // 从下往上，越靠后越在前面
        {"file": "地毯.png", "name": "01_地毯", "box": [-40, 990, 1480, 1440],
         "fit": "fill", "crop": [0, 12, 0, 0], "note": "AI 补全"},
        {"file": "桌布.png", "name": "02_桌布", "box": [0, 480, 1330, 1155], "fit": "contain"}
      ],
      "texts": {                              // 可选：从原图里提"只有字"的透明层
        "source": "原图.jpg",
        "boxes": [[40, 90, 700, 350], [1080, 1330, 1390, 1400]]
      }
    }

要点：
- `fit=contain` 等比塞进 box 并居中（不拉伸），`fill` 等比撑满 box 后裁掉溢出（适合地毯、地面这类要出血的物体）。
- `crop` 是 [左, 上, 右, 下]，在去背之前按源图像素裁掉，用来切掉 AI 图边缘的白边/毛边。
- 白底去背用"从四边框往里漫"的连通近白区，物体把背景切成几块也不会漏；白瓷器内腔因为被轮廓包住不会被误删。
- `texts` 会把原图里的白字按行拆成独立的透明像素层（alpha 只覆盖笔画，不带底色方块），层名 `07_文字NN`。
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2
from PIL import Image
from psd_tools import PSDImage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jpg2psd as J  # noqa: E402


def cut_white(path, crop=None, bg_lum=208, bg_sat=22, kill_white_haze=False, drop_white_all=False):
    """白底图 → RGBA（透明背景），返回 (rgba, x_off, y_off)。

    drop_white_all=True 时不再只删"和画框连通的底色"，画框内部被围住的白色也一起删——
    桌腿、铁架这类"框式"物体必须开，否则腿之间会留一块块白底。
    """
    im = np.array(Image.open(path).convert("RGB"))
    if crop:
        l, t, r, b = crop
        im = im[t:im.shape[0] - b if b else im.shape[0], l:im.shape[1] - r if r else im.shape[1]]
    lum = im.mean(axis=2)
    sat = im.max(axis=2).astype(np.int16) - im.min(axis=2)
    near = ((lum >= bg_lum) & (sat <= bg_sat)).astype(np.uint8)
    h, w = near.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    ff = near.copy()
    border = [(x, 0) for x in range(w)] + [(x, h - 1) for x in range(w)] + \
             [(0, y) for y in range(h)] + [(w - 1, y) for y in range(h)]
    for sx, sy in border:
        if ff[sy, sx] == 1:
            cv2.floodFill(ff, mask, (sx, sy), 2)
    if drop_white_all:
        ff[ff == 1] = 2
    alpha = np.where(ff == 2, 0, 255).astype(np.uint8)
    # 清掉边缘零碎斑点（白色物体的白底一键就碎，留着会在成图上出现白屑）
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 8).astype(np.uint8), 8)
    if n > 1:
        total = stats[1:, cv2.CC_STAT_AREA].sum()
        keep = np.zeros(n, bool)
        for i in range(1, n):
            keep[i] = stats[i, cv2.CC_STAT_AREA] >= max(40, total * 0.002)
        alpha = np.where(keep[labels], alpha, 0).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)
    if kill_white_haze:
        # 去掉"浅白色雾状残留"（AI 图里带进来的原图文字/白边），彩色主体和深色枝干不受影响
        haze = (sat <= 46) & (lum >= 158) & (lum <= 248)
        alpha[haze] = 0
    ys, xs = np.where(alpha > 8)
    if len(ys) == 0:
        raise SystemExit("去背之后是空的: " + path)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return np.dstack([im[y0:y1, x0:x1], alpha[y0:y1, x0:x1]]), x0, y0


def place(rgba, box, fit="contain"):
    """把抠好的物体放进画布坐标 box=(x0,y0,x1,y1)。"""
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    ch, cw = rgba.shape[:2]
    s = min(bw / cw, bh / ch) if fit == "contain" else max(bw / cw, bh / ch)
    nw, nh = max(1, int(round(cw * s))), max(1, int(round(ch * s)))
    arr = np.array(Image.fromarray(rgba, "RGBA").resize((nw, nh), Image.LANCZOS))
    if fit == "contain":
        nx = x0 + (bw - nw) // 2
        ny = y0 + (bh - nh) // 2
    else:                      # fill：左上角对齐，溢出的部分留给画布裁掉
        nx, ny = x0, y0
    return arr, nx, ny


def clip_to_canvas(arr, nx, ny, W, H):
    """把超出画布的部分裁掉，返回新数组和新偏移。"""
    h, w = arr.shape[:2]
    x0, y0 = max(0, nx), max(0, ny)
    x1, y1 = min(W, nx + w), min(H, ny + h)
    if x1 <= x0 or y1 <= y0:
        return None, 0, 0
    return arr[y0 - ny:y1 - ny, x0 - nx:x1 - nx], x0, y0


def glyph_layers(rgb, boxes, min_gap=8):
    """从原图里提"只有字"的透明层，按行分组。"""
    out = []
    for (x0, y0, x1, y1) in boxes:
        crop = rgb[y0:y1, x0:x1].astype(np.float32)
        lum = crop.mean(axis=2)
        bg = cv2.medianBlur(lum.astype(np.uint8), 51).astype(np.float32)
        alpha = np.clip((lum - bg) / 42.0, 0, 1)
        sat = crop.max(axis=2) - crop.min(axis=2)
        # 只认"又白又平"的像素：彩色高光、亮木纹不能当字
        alpha[(sat > 45) | (lum < 190)] = 0
        alpha[alpha < 0.28] = 0
        m = cv2.morphologyEx((alpha * 255).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        rows = (m > 0).sum(axis=1)
        segs, start = [], None
        for i, v in enumerate(rows):
            if v > 2 and start is None:
                start = i
            elif v <= 2 and start is not None:
                if i - start > 6:
                    segs.append([start, i])
                start = None
        if start is not None and len(rows) - start > 6:
            segs.append([start, len(rows)])
        merged = []
        for s in segs:
            if merged and s[0] - merged[-1][1] < min_gap:
                merged[-1][1] = s[1]
            else:
                merged.append(s)
        for s, e in merged:
            s2, e2 = max(0, s - 3), min(m.shape[0], e + 3)
            sub = m[s2:e2]
            ys, xs = np.where(sub > 0)
            if len(ys) < 40:
                continue
            cx0, cx1 = xs.min(), xs.max() + 1
            a = sub[:, cx0:cx1]
            rgba = np.dstack([np.full(a.shape + (3,), 255, np.uint8), a])
            out.append((rgba, x0 + cx0, y0 + s2))
    return out


def build(spec, out_path):
    W, H = spec.get("canvas", [1440, 1440])
    specs = []
    bgfile = spec.get("background")
    if bgfile:
        bg = Image.open(bgfile).convert("RGB").resize((W, H), Image.LANCZOS)
        specs.append(J.LayerSpec("00_背景(空场景)", np.dstack([np.array(bg), np.full((H, W), 255, np.uint8)]),
                                 note="底层场景：上面所有物体都能移走"))
    for item in spec.get("layers", []):
        rgba, _, _ = cut_white(item["file"], item.get("crop"),
                              kill_white_haze=item.get("kill_white_haze", False),
                              drop_white_all=item.get("drop_white_all", False))
        arr, nx, ny = place(rgba, item["box"], item.get("fit", "contain"))
        arr, nx, ny = clip_to_canvas(arr, nx, ny, W, H)
        if arr is None:
            print("  跳过（完全在画布外）: %s" % item["name"])
            continue
        specs.append(J.LayerSpec(item["name"], arr, left=nx, top=ny,
                                 note=item.get("note", "AI 拆分，%d×%d @(%d,%d)" % (arr.shape[1], arr.shape[0], nx, ny))))
        print("  %-16s %4d×%-4d @(%d,%d)" % (item["name"], arr.shape[1], arr.shape[0], nx, ny))
    texts = spec.get("texts")
    if texts:
        rgb = np.array(Image.open(texts["source"]).convert("RGB").resize((W, H), Image.LANCZOS))
        n = 0
        for rgba, tx, ty in glyph_layers(rgb, texts["boxes"]):
            n += 1
            name = "07_文字%02d" % n
            specs.append(J.LayerSpec(name, rgba, left=tx, top=ty, note="单行文字，可单独改色/隐藏"))
            print("  %-16s %4d×%-4d @(%d,%d)" % (name, rgba.shape[1], rgba.shape[0], tx, ty))
    J.write_psd(specs, (W, H), out_path)
    p = PSDImage.open(out_path)
    comp = np.array(p.composite().convert("RGB"))
    Image.fromarray(comp).save(os.path.splitext(out_path)[0] + "_预览.png")
    print("完成 %s  %d 层  %s" % (out_path, len(specs), comp.shape))


def main():
    ap = argparse.ArgumentParser(description="把单物体白底图组装成多层 PSD")
    ap.add_argument("spec", help="布局 JSON 路径")
    ap.add_argument("-o", "--out", help="输出 PSD 路径（默认与 JSON 同名）")
    args = ap.parse_args()
    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)
    out = args.out or os.path.splitext(args.spec)[0] + ".psd"
    build(spec, out)


if __name__ == "__main__":
    main()

