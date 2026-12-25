#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
jpg2psd —— 把一张扁平的位图（JPG / PNG / WebP）拆成可编辑的多层 PSD。

图层（括号里是 Photoshop 里的顺序，自下而上）：

  00_背景底图(补全)   主体位置用内容填充补平，可直接换色/换图
  01_色块 01..K       按颜色聚类拆出的每个色块/图形，一层一块，可单独移动、改色
  02_低频_光影        频率分离的下层：色调、明暗、脏点
  03_高频_细节        频率分离的上层（线性光）：毛孔、纹理、瑕疵
  04_主体(抠像)       带 alpha 的主体，可单独拖走、替换、加效果
  05_投影             主体投影（正片叠底）
  06_线稿(正片叠底)    描线/边缘，可改颜色和浓度
  07_文字 01..N       每段文字独立成层，带透明通道，可直接删改

所有层都是普通像素层 + 透明通道，图层名是中文，混合模式已设好，打开 PS 即可编辑。

命令行
------
  python jpg2psd.py 图片.jpg                      # 默认 auto，输出同名 .psd
  python jpg2psd.py 图片.jpg -o 输出.psd
  python jpg2psd.py 海报.jpg --mode design --blocks 10 --dump-layers
  python jpg2psd.py 照片.jpg --mode photo --freq
  python jpg2psd.py ./素材目录 --batch -o ./psd输出
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LOG_PREFIX = "[jpg2psd]"


def log(msg: str) -> None:
    print(f"{LOG_PREFIX} {msg}", flush=True)


# ----------------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------------


def load_image(path: str) -> np.ndarray:
    """读图 → EXIF 摆正 → RGB uint8。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            bg.alpha_composite(im)
            im = bg
        im = im.convert("RGB")
        return np.array(im, dtype=np.uint8)


def to_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def fit_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    m = max(h, w)
    if max_side <= 0 or m <= max_side:
        return img, 1.0
    s = max_side / float(m)
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s


def box_blur(x: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    return cv2.blur(x, (k, k), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """He 的导向滤波：用原图当引导，把粗糙 mask 的边缘贴到真实轮廓上。"""
    g = to_float(guide) if guide.dtype == np.uint8 else guide.astype(np.float32)
    p = src.astype(np.float32)
    if g.ndim == 3:
        g = cv2.cvtColor((np.clip(g, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mean_i = box_blur(g, radius)
    mean_p = box_blur(p, radius)
    corr_i = box_blur(g * g, radius)
    corr_ip = box_blur(g * p, radius)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return np.clip(box_blur(a, radius) * g + box_blur(b, radius), 0.0, 1.0)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def border_uniformity(img: np.ndarray) -> float:
    """边框像素的颜色标准差（0-255 尺度），越小说明背景越干净。"""
    h, w = img.shape[:2]
    t = max(1, int(round(min(h, w) * 0.04)))
    strips = [img[:t], img[-t:], img[:, :t], img[:, -t:]]
    px = np.concatenate([s.reshape(-1, 3) for s in strips], axis=0).astype(np.float32)
    return float(px.std(axis=0).mean())


def crop_rgba(rgba: np.ndarray):
    """裁到非透明包围盒，返回 (图, left, top)。全透明返回 None。"""
    alpha = rgba[..., 3]
    ys, xs = np.where(alpha > 0)
    if len(ys) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return rgba[y0:y1, x0:x1], x0, y0


# ----------------------------------------------------------------------------
# 1. 主体抠像
# ----------------------------------------------------------------------------


@dataclass
class SubjectResult:
    alpha: np.ndarray
    area_ratio: float
    method: str


def segment_subject(img: np.ndarray, work_side: int = 900, iters: int = 4) -> SubjectResult:
    """GrabCut + 导向滤波细化，得到比较贴边的主体 alpha。"""
    h, w = img.shape[:2]
    small, _ = fit_max_side(img, work_side)
    sh, sw = small.shape[:2]

    mask = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
    pad_x, pad_y = max(2, int(sw * 0.02)), max(2, int(sh * 0.02))
    mask[:pad_y] = cv2.GC_BGD
    mask[-pad_y:] = cv2.GC_BGD
    mask[:, :pad_x] = cv2.GC_BGD
    mask[:, -pad_x:] = cv2.GC_BGD

    if border_uniformity(small) < 30:
        border = np.concatenate([small[:pad_y].reshape(-1, 3), small[-pad_y:].reshape(-1, 3),
                                 small[:, :pad_x].reshape(-1, 3), small[:, -pad_x:].reshape(-1, 3)])
        bg_color = np.median(border, axis=0)
        dist = np.linalg.norm(small.astype(np.float32) - bg_color, axis=2)
        near_bg = dist < max(18.0, float(np.percentile(dist, 12)) + 12.0)
        mask[near_bg & (mask != cv2.GC_BGD)] = cv2.GC_PR_BGD

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return SubjectResult(np.ones((h, w), np.float32), 1.0, "none")

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    n, lab, stats, _ = cv2.connectedComponentsWithStats((fg > 0).astype(np.uint8), 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.argsort(areas)[::-1][:3]
        out = np.zeros_like(fg)
        for i in keep:
            if areas[i] >= fg.size * 0.004:
                out[lab == (i + 1)] = 255
        fg = out

    fg_full = cv2.resize(fg.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = guided_filter(img, fg_full, radius=max(4, int(min(h, w) * 0.008)), eps=2e-3)
    alpha = smoothstep(0.42, 0.62, alpha)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

    core = (alpha > 0.6).astype(np.uint8)
    core = cv2.erode(core, np.ones((3, 3), np.uint8), iterations=1)
    edge_band = cv2.dilate(core, np.ones((5, 5), np.uint8)) - core
    alpha = np.where(edge_band > 0, alpha * 0.55, alpha)
    alpha = np.where(core > 0, np.maximum(alpha, 0.97), alpha)

    return SubjectResult(alpha.astype(np.float32), float((alpha > 0.5).mean()), "grabcut+guided")


def looks_like_isolatable(img: np.ndarray, res: SubjectResult, mode: str = "photo") -> bool:
    if res.method == "none":
        return False
    if not (0.06 <= res.area_ratio <= 0.92):
        return False
    a = res.alpha > 0.5
    edges = [a[0].mean(), a[-1].mean(), a[:, 0].mean(), a[:, -1].mean()]
    if max(edges) > 0.55:
        return False
    if mode != "photo":
        # 设计稿：只有背景足够干净、前景是一整块时才算"可分离主体"
        if border_uniformity(img) > 18.0:
            return False
        n, _, stats, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8), 8)
        if n > 2:
            areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
            if areas.max() / max(areas.sum(), 1.0) < 0.85:
                return False
    return True


# ----------------------------------------------------------------------------
# 2. 背景补全
# ----------------------------------------------------------------------------


def make_background_plate(img: np.ndarray, alpha: np.ndarray | None, smooth: bool = True) -> np.ndarray:
    """把主体挖掉的位置用内容填充补平，得到一张可以直接替换的干净底图。"""
    if alpha is None:
        return img.copy()
    hole = (alpha > 0.45).astype(np.uint8)
    if hole.mean() < 1e-4:
        return img.copy()
    hole = cv2.dilate(hole, np.ones((7, 7), np.uint8), iterations=1)
    hole = cv2.morphologyEx(hole, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m255 = (hole * 255).astype(np.uint8)

    h, w = img.shape[:2]
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ratio = hole.mean()

    if ratio > 0.10 or max(h, w) > 2400:
        s = 6
        small = cv2.resize(bgr, (max(8, w // s), max(8, h // s)), interpolation=cv2.INTER_AREA)
        ms = cv2.resize(m255, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        ms = cv2.dilate(ms, np.ones((5, 5), np.uint8))
        filled = cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA)
        filled = cv2.GaussianBlur(filled, (0, 0), 3)
        up = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
        detail = cv2.GaussianBlur(bgr, (0, 0), 0.8)
        band = cv2.GaussianBlur(m255.astype(np.float32) / 255.0, (0, 0), 6)[..., None]
        out = (up * band + detail * (1 - band)).astype(np.uint8)
        out = np.where(hole[..., None] > 0, out, bgr)
    else:
        out = cv2.inpaint(bgr, m255, 7, cv2.INPAINT_TELEA)
        ring = cv2.dilate(m255, np.ones((9, 9), np.uint8))
        soft = cv2.GaussianBlur(out, (0, 0), 4)
        out = np.where(ring[..., None] > 0, soft, out)

    out = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2RGB)
    if smooth:
        out = cv2.bilateralFilter(out, 7, 30, 7)
    return out


# ----------------------------------------------------------------------------
# 3. 色块分层
# ----------------------------------------------------------------------------


@dataclass
class Block:
    mask: np.ndarray
    color: tuple
    area: int
    index: int = 0


def _kmeans_centers(img: np.ndarray, k: int) -> np.ndarray:
    small, _ = fit_max_side(img, 640)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 24, 0.6)
    _, _, centers = cv2.kmeans(lab, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return centers


def _assign_labels(img: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """把全图像素按 Lab 距离归到最近的聚类中心，按行分块，避免爆内存。"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    labels = np.empty((h, w), np.uint8)
    k = centers.shape[0]
    step = max(16, int(2_000_000 // max(w, 1)))
    cf = centers.astype(np.float32).reshape(k, 1, 1, 3)
    for y in range(0, h, step):
        chunk = lab[y:y + step].astype(np.float32)
        d = np.sum((chunk[None, ...] - cf) ** 2, axis=-1)
        labels[y:y + step] = np.argmin(d, axis=0).astype(np.uint8)
    return labels


def parse_recolor(text: str) -> list[tuple[tuple, tuple]]:
    """解析 --recolor "#214585=#1B6E5A,#D64A39=#E4572E"。支持 "#RRGGBB" / "RRGGBB"。"""
    out = []
    if not text:
        return out
    for pair in text.replace("；", ",").replace("，", ",").split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        a, b = [t.strip().lstrip("#") for t in pair.split("=", 1)]
        if len(a) != 6 or len(b) != 6:
            continue
        try:
            out.append((tuple(int(a[i:i + 2], 16) for i in (0, 2, 4)),
                        tuple(int(b[i:i + 2], 16) for i in (0, 2, 4))))
        except ValueError:
            continue
    return out


def lookup_recolor(table, color, tol: float = 34.0):
    """找到这个主色对应的新颜色；没有就返回 None。"""
    if not table:
        return None
    best, bestd = None, 1e9
    for old, new in table:
        d = float(np.linalg.norm(np.array(old, np.float32) - np.array(color, np.float32)))
        if d < bestd:
            best, bestd = new, d
    return best if bestd <= tol else None


def extract_palette(img: np.ndarray, k: int = 6, work_side: int = 320):
    """提一组主色，按面积从大到小，返回 [(rgb, 占比)]。"""
    small, _ = fit_max_side(img, work_side)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(lab, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    rgb = cv2.cvtColor(np.uint8(centers.reshape(1, -1, 3)), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    counts = np.bincount(labels.ravel(), minlength=k)
    order = np.argsort(-counts)
    total = float(labels.size)
    pal = [[np.array(rgb[i], np.float32), float(counts[i]) / total] for i in order]
    # 合并几乎一样的色（k-means 常把同一片浅色切成两三个）
    merged = []
    for c, f in pal:
        for m in merged:
            if float(np.linalg.norm(m[0] - c)) < 14.0:
                m[1] += f
                break
        else:
            merged.append([c, f])
    merged.sort(key=lambda t: -t[1])
    return [(tuple(int(v) for v in c), f) for c, f in merged]


def build_recolor_map(src_pal, ref_pal, min_frac: float = 0.012):
    """把"原图主色"按明度排队，逐个对应到"参考图主色"，得到换色表。

    平涂设计稿里明度顺序基本就是角色顺序（深底色→浅底色、亮标题→亮标题），
    比按 Lab 距离硬配更稳：风格图往往整体色相都变了，距离配不准。
    """
    def lum(c):
        return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]

    src = [(c, f) for c, f in src_pal if f >= min_frac]
    ref = [(c, f) for c, f in ref_pal if f >= min_frac]
    if not src or not ref:
        return []

    def sat(c):
        return max(c) - min(c)

    src.sort(key=lambda t: -t[1])
    ref.sort(key=lambda t: -t[1])
    vivid = [c for c, _f in ref if sat(c) >= 50] or [c for c, _f in ref[:1]]
    vivid.sort(key=lum)
    plain = [c for c, _f in ref if sat(c) < 50] or [c for c, _f in ref]
    plain.sort(key=lum)

    pairs, ai = [], 0
    m_plain = len(plain) - 1
    lums = sorted(lum(c) for c, _f in src)
    for a, frac in src:
        la = lum(a)
        if la < 20 or la > 242:                     # 纯黑/近白（二维码、描边、白底）不动
            continue
        if sat(a) >= 50 and frac < 0.35 and vivid:  # 小面积的高饱和色 → 参考图的强调色
            b = vivid[ai % len(vivid)]
            ai += 1
        else:                                       # 其余按"明暗排名"取参考图同位置的色
            p = 0.0 if len(lums) == 1 else lums.index(la) / (len(lums) - 1)
            b = plain[int(round(p * m_plain))]
        pairs.append((a, b))
    return pairs


def recolor_to_text(table) -> str:
    return ",".join("#%02X%02X%02X=#%02X%02X%02X" % (a + b) for a, b in table)


def choose_k(img: np.ndarray, want: int) -> int:
    small, _ = fit_max_side(img, 320)
    q = (small // 24).astype(np.int16)
    uniq = len({tuple(p) for p in q.reshape(-1, 3)[::3]})
    if uniq <= 3:
        return max(2, uniq)
    if uniq <= 40:
        return int(min(want, max(3, uniq // 2)))
    return int(min(want, 12))


def segment_blocks(img: np.ndarray, k: int, min_area_ratio: float = 0.004) -> list[Block]:
    h, w = img.shape[:2]
    k = max(2, min(k, 24))
    centers = _kmeans_centers(img, k)
    labels = _assign_labels(img, centers)
    labels = cv2.medianBlur(labels, 5)

    counts = np.bincount(labels.ravel(), minlength=k)
    order = np.argsort(counts)[::-1]
    min_area = int(h * w * min_area_ratio)
    keep_ids = [int(i) for i in order if counts[i] >= min_area] or [int(order[0])]

    remap = np.arange(k, dtype=np.uint8)
    for lid in range(k):
        if lid in keep_ids:
            continue
        m = (labels == lid)
        if m.sum() == 0:
            continue
        ring = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        ring &= ~m
        neigh = labels[ring]
        if neigh.size:
            vals, cnts = np.unique(neigh, return_counts=True)
            valid = [(int(v), int(c)) for v, c in zip(vals, cnts) if int(v) in keep_ids]
            if valid:
                remap[lid] = max(valid, key=lambda t: t[1])[0]
    if len(keep_ids) != k:
        labels = remap[labels]

    blocks: list[Block] = []
    for lid in sorted({int(v) for v in np.unique(labels)}):
        m = (labels == lid).astype(np.uint8)
        if m.sum() == 0:
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if m.sum() == 0:
            continue
        rgb = img[m > 0].reshape(-1, 3)
        color = tuple(int(c) for c in np.median(rgb, axis=0))
        blocks.append(Block(mask=m.astype(np.float32), color=color, area=int(m.sum())))

    blocks.sort(key=lambda b: b.area, reverse=True)
    for i, b in enumerate(blocks):
        b.index = i + 1
    return blocks


def merge_similar_blocks(blocks: list[Block], thresh: float = 7.0) -> list[Block]:
    """颜色几乎一样的两层（比如渐变背景被切成几条色带）合成一层。"""
    if len(blocks) < 2:
        return blocks
    img = np.array([[b.color for b in blocks]], dtype=np.uint8)
    labs = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)

    parent = list(range(len(blocks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            dl = abs(float(labs[i][0] - labs[j][0]))
            dab = float(np.linalg.norm(labs[i][1:] - labs[j][1:]))
            same_dist = float(np.linalg.norm(labs[i] - labs[j])) <= thresh
            # 同一色调（色度几乎一样、只有明度差）算一层：渐变背景不该被切成几条色带
            same_tint = (dab <= thresh * 1.7) and (dl <= 50)
            if same_dist or same_tint:
                parent[find(j)] = find(i)

    groups: dict[int, list[Block]] = {}
    for i, b in enumerate(blocks):
        groups.setdefault(find(i), []).append(b)

    out = []
    for members in groups.values():
        mask = np.zeros_like(members[0].mask)
        for b in members:
            mask = np.maximum(mask, b.mask)
        color = tuple(int(c) for c in np.median(
            np.array([b.color for b in members] * 1, dtype=np.float32), axis=0))
        out.append(Block(mask=mask, color=color, area=int(mask.sum())))
    out.sort(key=lambda b: b.area, reverse=True)
    for i, b in enumerate(out):
        b.index = i + 1
    if len(out) != len(blocks):
        log(f"  近似色合并：{len(blocks)} → {len(out)} 层")
    return out


# ----------------------------------------------------------------------------
# 4. 频率分离
# ----------------------------------------------------------------------------


def frequency_split(img: np.ndarray, radius: float | None = None):
    h, w = img.shape[:2]
    r = radius or max(2.0, min(h, w) * 0.006)
    f = to_float(img)
    low = cv2.GaussianBlur(f, (0, 0), r)
    high = f - low + 0.5
    return np.clip(low, 0, 1), np.clip(high, 0, 1)


# ----------------------------------------------------------------------------
# 5. 线稿
# ----------------------------------------------------------------------------


def extract_lines(img: np.ndarray, alpha: np.ndarray | None = None, strength: float = 1.0) -> np.ndarray:
    """返回 RGBA：描线 + 透明底，配合正片叠底使用。

    只取"比周围更暗/有强边缘"的细线，避免把大面积深色背景整块压进来。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 40, 5)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    e = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (0, 0), 0.7)

    # 相对背景的压暗量：局部中值当背景，只有"比背景明显更暗"的细笔画才算描线
    bg = cv2.medianBlur(gray, 15).astype(np.float32)
    rel = np.clip((bg - gray.astype(np.float32)) / np.maximum(28.0, bg * 0.22), 0, 1)
    # 描线是细的：横向/纵向至少一个方向很快回到背景
    thin = cv2.GaussianBlur(rel, (0, 0), 1.2)
    rel = np.where(rel > thin * 0.9, rel, rel * 0.35)

    a = np.clip(np.maximum(e * 0.85, rel * 0.95) * strength, 0, 1)
    if alpha is not None:
        a = a * np.clip(alpha * 1.2, 0, 1)
    rgba = np.zeros((*gray.shape, 4), np.uint8)
    rgba[..., :3] = np.array([24, 24, 24], np.uint8)
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return rgba


def text_patch(img: np.ndarray, box, pad: int = 20, t_lo: float = 5.0, t_hi: float = 34.0,
               thr: int = 12):
    """抠出一段文字：以"局部中值背景"为参照算笔画 alpha。

    返回 (rgba, mask, (x0, y0))；mask 是二值笔画图，用来把文字从底图里挖掉。
    """
    h, w = img.shape[:2]
    x, y, bw, bh = box
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    patch = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    # 核不能太大：笔画密集处窗口里若有一半以上是字，中值会被抬成字色，
    # 笔画和背景的差异就算不出来，字抹不干净；但也不能随框无限变大——
    # 大的文字框（整块标题区）核到上百像素时，实拍底纹会被中值抹平，
    # 差异铺满整框，反而把整片背景抹花。上限 35。
    k = max(9, min(int(min(patch.shape[:2]) // 5) | 1, 35))
    bg = cv2.medianBlur(gray, k)
    diff = cv2.absdiff(gray, bg).astype(np.float32)

    a = smoothstep(t_lo, t_hi, diff)
    a = cv2.GaussianBlur(a, (0, 0), 0.6)

    rgba = np.zeros((*patch.shape[:2], 4), np.uint8)
    rgba[..., :3] = patch
    rgba[..., 3] = (a * 255).astype(np.uint8)
    mask = (diff > thr).astype(np.uint8)
    return rgba, mask, (x0, y0)


def _stroke_response(patch: np.ndarray, k: int = 15):
    """亮/暗细笔画响应：顶帽（原图 - 开运算）抓亮细线，底帽（闭运算 - 原图）抓暗细线。

    开运算会削掉比核细的亮结构，所以"原图比开运算结果亮多少"就是亮笔画强度；
    闭运算会填掉比核细的暗结构，同理得到暗笔画强度。
    实拍底纹是细碎低对比纹理，响应小；叠加文字笔画对比大，响应高。
    """
    g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    gf = g.astype(np.float32)
    opn = cv2.morphologyEx(g, cv2.MORPH_OPEN, kk).astype(np.float32)
    cls = cv2.morphologyEx(g, cv2.MORPH_CLOSE, kk).astype(np.float32)
    return gf - opn, cls - gf


def text_patch_photo(img: np.ndarray, box, pad: int = 10, k: int = 15):
    """实拍图上的叠加文字：按"这一行字自己的颜色"取，而不是按局部中值比。

    实测最稳的判据是：叠加字通常是近白（或近黑）的纯色，而实拍底纹是暖色、
    低对比的细纹。所以先取框内最亮 1% 的像素当"文字亮度"，往下放 12 级当门槛，
    再要求低饱和；布料奶油色、红色花纹、木纹都会被挡在外面。
    """
    h, w = img.shape[:2]
    x, y, bw, bh = [int(v) for v in box]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return np.zeros((1, 1, 4), np.uint8), np.zeros((1, 1), np.uint8), (x0, y0)
    f = patch.astype(np.int16)
    gray = f.mean(axis=2)
    sat = f.max(axis=2) - f.min(axis=2)

    thr_hi = max(228.0, float(np.percentile(gray, 99.0)) - 12.0)
    m = ((gray >= thr_hi) & (sat <= 45)).astype(np.uint8)
    if m.mean() < 0.0025:                       # 没有亮字，试试深色字
        thr_lo = min(48.0, float(np.percentile(gray, 1.0)) + 12.0)
        m = ((gray <= thr_lo) & (sat <= 60)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # 只留成笔画的连通块：细碎高光、木纹亮点面积很小，筛掉才不会把底纹一起抹了
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        a_ = stats[i, cv2.CC_STAT_AREA]
        hh_ = stats[i, cv2.CC_STAT_HEIGHT]
        if a_ >= 40 and hh_ >= 6:
            keep[i] = True
    m = keep[lab].astype(np.uint8)
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)
    rgba = np.zeros((*patch.shape[:2], 4), np.uint8)
    rgba[..., :3] = patch
    rgba[..., 3] = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return rgba, m, (x0, y0)


def remove_text_photo(img: np.ndarray, boxes, pad: int = 8, k: int = 15):
    """实拍图去字：只补笔画像素本身，周边纹理不动，所以不会把背景抹花。

    只跑一遍：结构核抓的是"比核细的笔画"，跑第二遍时桌布/木纹这类细纹理会被
    当成笔画一起抹掉（试过，桌面直接被填糊），所以宁可一次把笔画放胖一点。
    """
    clean = img.copy()
    h, w = img.shape[:2]
    full = np.zeros((h, w), np.uint8)
    for box in boxes:
        rgba, m, (x0, y0) = text_patch_photo(img, box, pad, k)
        if m.size == 0 or m.mean() < 0.0008 or m.mean() > 0.55:
            continue                                # 空框，或笔画铺满整框（不是文字）
        ph, pw = m.shape
        patch = clean[y0:y0 + ph, x0:x0 + pw]
        a = rgba[..., 3].astype(np.float32) / 255.0
        md = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
        bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, (md * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        filled = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB).astype(np.float32)
        soft = np.clip(a * 2.4, 0, 1)[..., None]
        patch[:] = np.clip(filled * soft + patch.astype(np.float32) * (1 - soft),
                           0, 255).astype(np.uint8)
        full[y0:y0 + ph, x0:x0 + pw] = np.maximum(full[y0:y0 + ph, x0:x0 + pw],
                                                  cv2.dilate(m, np.ones((3, 3), np.uint8)))
    return clean, full


def _flat_ratio(patch: np.ndarray) -> float:
    """局部方差很小的像素占比，用来判断这块底是平涂/渐变还是实拍纹理。"""
    g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu = cv2.blur(g, (5, 5))
    var = cv2.blur(g * g, (5, 5)) - mu * mu
    return float((var < 8.0).mean())


def _is_graphic(img: np.ndarray, box) -> bool:
    """又方又密、还带大片纯黑的块多半是二维码/图标，别当文字抹掉。"""
    _, m, (x0, y0) = text_patch(img, box)
    patch = img[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
    dark = (cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) < 60).mean()
    return dark > 0.18 and m.mean() > 0.2


def _ink_density(img: np.ndarray, box) -> float:
    """框内笔画像素占比，用来区分文字行和二维码/图标这类满格图形。"""
    _, m, _ = text_patch(img, box)
    return float(m.mean())


def _split_text_rows(img: np.ndarray, box, thr: float = 22.0, min_ink: float = 0.03):
    """把一个大的文字框按"有笔画的横条"切成一行一行。

    自动检测在实拍图上容易把标题区并成一个大框（可能占满上半张图），
    按框整体抹字就会把整片背景糊掉；先切成真行，抹字范围才收得住。
    """
    h, w = img.shape[:2]
    x, y, bw, bh = [int(v) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    patch = img[y0:y1, x0:x1]
    if patch.shape[0] < 12 or patch.shape[1] < 12:
        return [box]
    g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    k = min(41, max(9, (min(patch.shape[:2]) // 5) | 1))
    d = cv2.absdiff(g, cv2.medianBlur(g, k)).astype(np.float32)
    ink = (d > thr).mean(axis=1)
    rows = ink > min_ink
    segs, s = [], None
    for i, v in enumerate(rows):
        if v and s is None:
            s = i
        elif not v and s is not None:
            segs.append((s, i))
            s = None
    if s is not None:
        segs.append((s, len(rows)))
    if not segs:
        return [box]
    merged = [list(segs[0])]
    for a, b in segs[1:]:
        hh = merged[-1][1] - merged[-1][0]
        if a - merged[-1][1] <= max(4, int(0.5 * hh)):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        if b - a < 10:
            continue
        ty0 = max(0, y0 + a - 6)
        ty1 = min(h, y0 + b + 6)
        tx0 = max(0, x0 - 6)
        tx1 = min(w, x1 + 6)
        out.append((tx0, ty0, tx1 - tx0, ty1 - ty0))
    return out or [box]


def remove_text(img: np.ndarray, boxes, pad: int = 20):
    """把文字从底图里抹掉。

    用"局部中值背景"填补笔画像素（而不是 inpaint），平涂/渐变底上更干净、
    不会拉丝；再按笔画软边过渡，避免留下淡淡的字影。
    """
    if not boxes:
        return img.copy(), None
    h, w = img.shape[:2]
    clean = img.copy()
    full = np.zeros((h, w), np.uint8)
    # 两遍：第二遍把第一遍剩下的浅浅的抗锯齿晕边再吃一次，阈值放低
    for i, (t_lo, t_hi, thr) in enumerate(((5.0, 34.0, 12), (2.5, 15.0, 5))):
      if i:
          img = clean
      for box in boxes:
        if _is_graphic(img, box):
            continue                                   # 二维码/图标之类的图形块，不抹
        rgba, m, (x0, y0) = text_patch(img, box, pad, t_lo, t_hi, thr)
        a = rgba[..., 3].astype(np.float32) / 255.0
        ph, pw = m.shape
        patch = clean[y0:y0 + ph, x0:x0 + pw]

        # 笔画用内容填充补掉（细笔画 + 小半径，平涂/渐变底都不会拉丝），
        # 再按软边把接缝过渡掉。
        # 掩膜除了"和中值背景不同"，还叠加"和这一块的底色不同"——
        # 密集字区域中值本身会被抬成字色，只靠中值会漏掉笔画、留下字形描边。
        out_px = patch[m == 0].reshape(-1, 3)
        base = np.median(out_px, axis=0) if out_px.shape[0] > 60 else np.median(patch.reshape(-1, 3), axis=0)
        dist = np.linalg.norm(patch.astype(np.float32) - base[None, None, :], axis=2)
        extra = np.zeros_like(m)
        # 这条"和底色不同就算笔画"的规则只对平涂/渐变底成立；
        # 实拍图（底纹、场景）整块都"和底色不同"，套上去会把背景抹成一片糊，
        # 所以先用平坦度判断这块底是不是平的。
        oy, ox = min(pad, ph - 1), min(pad, pw - 1)
        y2, x2 = min(ph, oy + box[3]), min(pw, ox + box[2])
        if _flat_ratio(patch) >= 0.5:
            extra[oy:y2, ox:x2] = (dist[oy:y2, ox:x2] > 18).astype(np.uint8)
        md = cv2.dilate(np.maximum(m, extra), np.ones((3, 3), np.uint8), iterations=1)
        bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, (md * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        filled = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB).astype(np.float32)
        soft = np.maximum(a, extra.astype(np.float32))
        soft = np.clip(a * 2.4, 0, 1)                      # 抗锯齿边也要抹干净
        soft = cv2.GaussianBlur(soft, (0, 0), 0.8)[..., None]
        patch[:] = np.clip(filled * soft + patch.astype(np.float32) * (1 - soft), 0, 255).astype(np.uint8)

        m3 = cv2.dilate(m, np.ones((3, 3), np.uint8))
        full[y0:y0 + ph, x0:x0 + pw] = np.maximum(full[y0:y0 + ph, x0:x0 + pw], m3)
    return clean, full


# ----------------------------------------------------------------------------
# 6. 文字
# ----------------------------------------------------------------------------


def _extend_band(box, ink: np.ndarray, gap_frac: float = 0.55, max_growth: float = 1.9):
    """沿文字排列方向往外扫，把"差最后一个字"的框补上。"""
    x, y, w, h = [int(v) for v in box]
    H, W = ink.shape
    horiz = w >= h
    limit_gap = max(3, int(gap_frac * (h if horiz else w)))

    def scan(start, step, side):
        nonlocal x, y, w, h
        gap, cur = 0, start
        while 0 <= cur < (W if horiz else H):
            if horiz:
                band = ink[max(0, y):min(H, y + h), cur]
            else:
                band = ink[cur, max(0, x):min(W, x + w)]
            if band.size and float(band.mean()) > 0.02:
                gap = 0
                if horiz and side > 0:
                    w = max(w, cur + 1 - x)
                elif horiz:
                    w = x + w - cur
                    x = cur
                elif side > 0:
                    h = max(h, cur + 1 - y)
                else:
                    h = y + h - cur
                    y = cur
            else:
                gap += 1
                if gap > limit_gap:
                    return
            cur += step

    scan(x + w, 1, 1)
    scan(x - 1, -1, -1)
    if horiz and w > box[2] * max_growth:
        w = int(box[2] * max_growth)
    if (not horiz) and h > box[3] * max_growth:
        h = int(box[3] * max_growth)
    return (x, y, w, h)


def _grow_box(box, ink: np.ndarray, pad_frac: float = 0.7, max_growth: float = 1.6):
    """把框扩到"和它相连的那片笔画"的边界，避免最后一个字被切在外面。"""
    x, y, w, h = [int(v) for v in box]
    my = int(h * pad_frac) + 6
    mx = int(w * 0.12) + 6
    y0, y1 = max(0, y - my), min(ink.shape[0], y + h + my)
    x0, x1 = max(0, x - mx), min(ink.shape[1], x + w + mx)
    sub = ink[y0:y1, x0:x1]
    if sub.size == 0:
        return box
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sub, 8)
    inner = lab[max(0, y - y0):max(0, y - y0) + h, max(0, x - x0):max(0, x - x0) + w]
    ids = np.unique(inner[inner > 0])
    if ids.size == 0:
        return box
    mask = np.isin(lab, ids)
    ys, xs = np.where(mask)
    nx0, nx1 = x0 + int(xs.min()), x0 + int(xs.max()) + 1
    ny0, ny1 = y0 + int(ys.min()), y0 + int(ys.max()) + 1
    if (nx1 - nx0) > w * max_growth or (ny1 - ny0) > h * max_growth:
        return box
    return (nx0, ny0, nx1 - nx0, ny1 - ny0)


def _covered(box, others) -> float:
    """box 有多大比例落在 others 这些框里。"""
    x, y, w, h = box
    m = np.zeros((h, w), np.uint8)
    for ox, oy, ow, oh in others:
        x1, y1 = max(x, ox), max(y, oy)
        x2, y2 = min(x + w, ox + ow), min(y + h, oy + oh)
        if x2 > x1 and y2 > y1:
            m[y1 - y:y2 - y, x1 - x:x2 - x] = 1
    return float(m.mean())


def _stacked_glyphs(gray: np.ndarray, box, max_side: int = 1600) -> int:
    """竖排里一列应该是"几个方字叠起来"，数一下方字个数。"""
    h, w = gray.shape[:2]
    x, y, bw, bh = box
    scale = min(1.0, max_side / max(h, w))
    sub = gray[int(y * scale):int((y + bh) * scale), int(x * scale):int((x + bw) * scale)]
    if sub.size < 100:
        return 0
    g = cv2.bilateralFilter(sub, 5, 35, 5)
    k = max(9, (min(g.shape) // 2) * 2 + 1)
    bg = cv2.medianBlur(g, k)
    diff = cv2.absdiff(g, bg)
    thr = max(16, float(np.median(diff)) + 8 * float(np.median(np.abs(diff - np.median(diff)))))
    ink = (diff > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    cnt = 0
    for i in range(1, n):
        cw, ch, area = stats[i, 2], stats[i, 3], stats[i, 4]
        if area < 0.004 * sub.size:
            continue
        if ch < 0.35 * sub.shape[0] and 0.4 <= cw / max(1, ch) <= 2.5:
            cnt += 1
    return cnt


def _gray_cache(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1, y1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / float(aw * ah + bw * bh - inter)


def _nms(boxes, thresh: float = 0.55):
    out = []
    for b in sorted(boxes, key=lambda t: t[2] * t[3], reverse=True):
        if all(_iou(b, o) < thresh for o in out):
            out.append(b)
    return out


def _drop_contained(boxes, thresh: float = 0.65):
    keep = []
    for b in sorted(boxes, key=lambda t: t[2] * t[3], reverse=True):
        x, y, w, h = b
        inside = False
        for kx, ky, kw, kh in keep:
            x0, y0 = max(x, kx), max(y, ky)
            x1, y1 = min(x + w, kx + kw), min(y + h, ky + kh)
            if x1 > x0 and y1 > y0 and (x1 - x0) * (y1 - y0) >= thresh * w * h:
                inside = True
                break
        if not inside:
            keep.append(b)
    return keep


def _ink_map(gray: np.ndarray, kernel: int):
    """笔画强度图：像素与"局部中值背景"的差异。"""
    k = max(9, kernel | 1)
    bg = cv2.medianBlur(gray, k)
    diff = cv2.absdiff(gray, bg).astype(np.float32)
    med = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med)))
    thr = max(20.0, med + 8.0 * mad)
    return diff, thr


def _ink_glyphs(gray: np.ndarray, diff: np.ndarray, thr: float, min_h: int, max_h: int):
    mask = (diff > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, ar = stats[i]
        if bh < max(8, min_h) or bh > max_h:
            continue
        if ar < 0.10 * bh * bh:
            continue
        if bw > 3.4 * bh:
            continue
        out.append((int(x), int(y), int(bw), int(bh)))
    return out


def _mser_glyphs(gray: np.ndarray, min_h: int, max_h: int):
    mser = cv2.MSER_create()
    mser.setMinArea(max(12, min_h * min_h // 5))
    mser.setMaxArea(max_h * max_h * 3)
    mser.setDelta(5)
    regions, _ = mser.detectRegions(gray)
    boxes = []
    for r in regions:
        x, y, w, h = cv2.boundingRect(r.reshape(-1, 1, 2))
        if h < min_h or h > max_h:
            continue
        ar = w / max(h, 1)
        if ar < 0.06 or ar > 3.2:
            continue
        fill = len(r) / max(w * h, 1)
        if fill < 0.10 or fill > 0.92:
            continue
        boxes.append((int(x), int(y), int(w), int(h)))
    return _nms(boxes)


def _group_lines(glyphs):
    """把字形框按"同一行、等高、间距合理"聚成文字行。"""
    if not glyphs:
        return []
    glyphs = sorted(glyphs, key=lambda b: (b[1] + b[3] / 2, b[0]))
    lines = []
    for x, y, w, h in glyphs:
        cy = y + h / 2.0
        best, best_d = None, 1e9
        for ln in lines:
            lh = ln["h"]
            if abs(cy - (ln["y"] + lh / 2.0)) > 0.45 * max(lh, h):
                continue
            if not (0.55 < h / max(lh, 1) < 1.8):
                continue
            gap = x - (ln["x"] + ln["w"])
            if gap < -0.6 * w or gap > 1.5 * max(lh, h):
                continue
            d = abs(cy - (ln["y"] + lh / 2.0)) + max(gap, 0) * 0.4
            if d < best_d:
                best, best_d = ln, d
        if best is None:
            lines.append({"x": x, "y": y, "w": w, "h": h, "n": 1, "hs": [h]})
        else:
            x1 = max(best["x"] + best["w"], x + w)
            y1 = max(best["y"] + best["h"], y + h)
            best["x"] = min(best["x"], x)
            best["y"] = min(best["y"], y)
            best["w"] = x1 - best["x"]
            best["h"] = y1 - best["y"]
            best["n"] += 1
            best["hs"].append(h)

    out = []
    for ln in lines:
        hs = np.array(ln["hs"], dtype=np.float32)
        if ln["n"] >= 3 and hs.std() / max(hs.mean(), 1.0) > 0.30:
            continue
        out.append((int(ln["x"]), int(ln["y"]), int(ln["w"]), int(ln["h"])))
    return _nms(out, 0.35)


def _merge_same_row(boxes, gap_factor: float = 2.2, ratio=(0.6, 1.65), cy_frac: float = 0.42):
    """把同一行里被空格/连字符切开的几段重新拼成一整行。"""
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        boxes.sort(key=lambda b: b[0])
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ax, ay, aw, ah = boxes[i]
                bx, by, bw, bh = boxes[j]
                if not (ratio[0] < ah / max(bh, 1) < ratio[1]):
                    continue
                if abs((ay + ah / 2.0) - (by + bh / 2.0)) > cy_frac * max(ah, bh):
                    continue
                gap = bx - (ax + aw)
                if gap < -0.4 * min(aw, bw) or gap > gap_factor * max(ah, bh):
                    continue
                x0, y0 = min(ax, bx), min(ay, by)
                x1 = max(ax + aw, bx + bw)
                y1 = max(ay + ah, by + bh)
                boxes[i] = (x0, y0, x1 - x0, y1 - y0)
                boxes.pop(j)
                changed = True
                break
            if changed:
                break
    return boxes


def detect_text_boxes(img: np.ndarray, min_ratio: float = 0.010, max_ratio: float = 0.18,
                      work_side: int = 1600, limit: int = 24, vertical: bool = True):
    """检测文字行，返回原图坐标下的框。

    横排用中值背景 + MSER；竖排靠"把图转 90° 再跑同一套横向检测"来实现，
    最后把竖排结果映射回原坐标、和横排结果去重合并。
    """
    boxes = _detect_horizontal(img, min_ratio, max_ratio, work_side, limit)
    if not vertical:
        return boxes
    H, W = img.shape[:2]
    rot = np.ascontiguousarray(np.rot90(img, -1))          # 顺时针 90°
    vboxes = _detect_horizontal(rot, min_ratio, max_ratio, work_side, limit)
    back = []
    for x, y, bw, bh in vboxes:
        back.append((int(y), int(H - 1 - (x + bw - 1)), int(bh), int(bw)))
    # 只收"明显竖着"的列，并且和已有横排框不重复
    keep = []
    for b in back:
        if b[3] < b[2] * 2.0:                 # 得明显是一列（高 ≥ 2 倍宽）
            continue
        if _covered(b, boxes) > 0.20:          # 压在横排文字里 → 是横排被切出来的假列
            continue
        if _stacked_glyphs(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), b) < 2:
            continue
        keep.append(b)
    merged = _merge_attached(boxes + keep)
    merged = _drop_contained(merged, 0.70)
    merged.sort(key=lambda b: (b[1], b[0]))
    return merged[:limit + 6]


def _merge_attached(boxes, gap_frac: float = 0.55):
    """把"同一列/同一行挨得很近"的框并起来（竖排被切成两段时用）。"""
    boxes = [list(map(int, b)) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ox = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                oy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
                wmin = min(a[2], b[2])
                hmin = min(a[3], b[3])
                same_col = ox > 0.6 * wmin
                same_row = oy > 0.6 * hmin
                if same_col and oy > -gap_frac * hmin:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]),
                                max(a[0] + a[2], b[0] + b[2]) - min(a[0], b[0]),
                                max(a[1] + a[3], b[1] + b[3]) - min(a[1], b[1])]
                    boxes.pop(j); changed = True; break
                if same_row and ox > -gap_frac * wmin:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]),
                                max(a[0] + a[2], b[0] + b[2]) - min(a[0], b[0]),
                                max(a[1] + a[3], b[1] + b[3]) - min(a[1], b[1])]
                    boxes.pop(j); changed = True; break
            if changed:
                break
    return [tuple(b) for b in boxes]


def _extend_band(box, ink: np.ndarray, gap_frac: float = 0.55, max_growth: float = 1.9):
    """沿文字排列方向往外扫，把"差最后一个字"的框补上。"""
    x, y, w, h = [int(v) for v in box]
    H, W = ink.shape
    horiz = w >= h
    limit_gap = max(3, int(gap_frac * (h if horiz else w)))

    def scan(start, step, side):
        nonlocal x, y, w, h
        gap, cur = 0, start
        while 0 <= cur < (W if horiz else H):
            if horiz:
                band = ink[max(0, y):min(H, y + h), cur]
            else:
                band = ink[cur, max(0, x):min(W, x + w)]
            if band.size and float(band.mean()) > 0.02:
                gap = 0
                if horiz and side > 0:
                    w = max(w, cur + 1 - x)
                elif horiz:
                    w = x + w - cur
                    x = cur
                elif side > 0:
                    h = max(h, cur + 1 - y)
                else:
                    h = y + h - cur
                    y = cur
            else:
                gap += 1
                if gap > limit_gap:
                    return
            cur += step

    scan(x + w, 1, 1)
    scan(x - 1, -1, -1)
    if horiz and w > box[2] * max_growth:
        w = int(box[2] * max_growth)
    if (not horiz) and h > box[3] * max_growth:
        h = int(box[3] * max_growth)
    return (x, y, w, h)


def _grow_box(box, ink: np.ndarray, pad_frac: float = 0.7, max_growth: float = 1.6):
    """把框扩到"和它相连的那片笔画"的边界，避免最后一个字被切在外面。"""
    x, y, w, h = [int(v) for v in box]
    my = int(h * pad_frac) + 6
    mx = int(w * 0.12) + 6
    y0, y1 = max(0, y - my), min(ink.shape[0], y + h + my)
    x0, x1 = max(0, x - mx), min(ink.shape[1], x + w + mx)
    sub = ink[y0:y1, x0:x1]
    if sub.size == 0:
        return box
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sub, 8)
    inner = lab[max(0, y - y0):max(0, y - y0) + h, max(0, x - x0):max(0, x - x0) + w]
    ids = np.unique(inner[inner > 0])
    if ids.size == 0:
        return box
    mask = np.isin(lab, ids)
    ys, xs = np.where(mask)
    nx0, nx1 = x0 + int(xs.min()), x0 + int(xs.max()) + 1
    ny0, ny1 = y0 + int(ys.min()), y0 + int(ys.max()) + 1
    if (nx1 - nx0) > w * max_growth or (ny1 - ny0) > h * max_growth:
        return box
    return (nx0, ny0, nx1 - nx0, ny1 - ny0)


def _covered(box, others) -> float:
    """box 有多大比例落在 others 这些框里。"""
    x, y, w, h = box
    m = np.zeros((h, w), np.uint8)
    for ox, oy, ow, oh in others:
        x1, y1 = max(x, ox), max(y, oy)
        x2, y2 = min(x + w, ox + ow), min(y + h, oy + oh)
        if x2 > x1 and y2 > y1:
            m[y1 - y:y2 - y, x1 - x:x2 - x] = 1
    return float(m.mean())


def _stacked_glyphs(gray: np.ndarray, box, max_side: int = 1600) -> int:
    """竖排里一列应该是"几个方字叠起来"，数一下方字个数。"""
    h, w = gray.shape[:2]
    x, y, bw, bh = box
    scale = min(1.0, max_side / max(h, w))
    sub = gray[int(y * scale):int((y + bh) * scale), int(x * scale):int((x + bw) * scale)]
    if sub.size < 100:
        return 0
    g = cv2.bilateralFilter(sub, 5, 35, 5)
    k = max(9, (min(g.shape) // 2) * 2 + 1)
    bg = cv2.medianBlur(g, k)
    diff = cv2.absdiff(g, bg)
    thr = max(16, float(np.median(diff)) + 8 * float(np.median(np.abs(diff - np.median(diff)))))
    ink = (diff > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    cnt = 0
    for i in range(1, n):
        cw, ch, area = stats[i, 2], stats[i, 3], stats[i, 4]
        if area < 0.004 * sub.size:
            continue
        if ch < 0.35 * sub.shape[0] and 0.4 <= cw / max(1, ch) <= 2.5:
            cnt += 1
    return cnt


def _gray_cache(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(aw * ah + bw * bh - inter)


def _detect_horizontal(img: np.ndarray, min_ratio: float = 0.010, max_ratio: float = 0.18,
                       work_side: int = 1600, limit: int = 24):
    """横向文字行检测（原始实现）。中值背景 + MSER 两路取并集。"""
    h, w = img.shape[:2]
    small, scale = fit_max_side(img, work_side)
    sh, sw = small.shape[:2]
    min_h = max(8, int(sh * min_ratio))
    max_h = max(min_h + 4, int(sh * max_ratio))
    kernel = max(9, (min(sh, sw) // 40) * 2 + 1)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 35, 5)
    diff, thr = _ink_map(gray, kernel)

    glyphs = _ink_glyphs(gray, diff, thr, min_h, max_h) + _mser_glyphs(gray, min_h, max_h)
    glyphs = _nms(glyphs, 0.5)
    lines = _merge_same_row(_group_lines(glyphs))
    # 第二遍：把比主字号明显小、但仍贴在同一行的碎片（比如"品"）并回去
    lines = _merge_same_row(lines, gap_factor=1.0, ratio=(0.38, 2.6), cy_frac=0.30)

    min_area = (sw * sh) * 0.0020
    ink = (diff > thr).astype(np.uint8)
    _, lab = cv2.connectedComponents(ink, 8, cv2.CV_32S)
    kept = []
    for x, y, bw, bh in lines:
        if bw * bh < min_area or bw < bh * 1.1:
            continue
        if float(ink[y:y + bh, x:x + bw].mean()) < 0.02:
            continue
        sub = lab[y:y + bh, x:x + bw]
        ids, counts = np.unique(sub[sub > 0], return_counts=True)
        big = int(sum(1 for c in counts if c > 0.004 * bw * bh))
        if big > 3.5 * (bw / max(bh, 1)) + 6:      # 二维码/网点这种碎块阵列
            continue
        kept.append((x, y, bw, bh))

    kept = [_extend_band(_grow_box(b, ink), ink) for b in kept]   # 补齐被切掉的边缘字（"品""盒"）
    kept = _drop_contained(kept, 0.65)
    kept = _nms(kept, 0.25)
    kept.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept = kept[:limit]

    inv = 1.0 / scale
    scaled = [(int(x * inv), int(y * inv), int(bw * inv), int(bh * inv)) for x, y, bw, bh in kept]
    scaled.sort(key=lambda b: (b[1], b[0]))
    return scaled


# ----------------------------------------------------------------------------
# 7. 投影
# ----------------------------------------------------------------------------


def extract_shadow(img: np.ndarray, alpha: np.ndarray, radius_ratio: float = 0.02):
    h, w = img.shape[:2]
    r = max(3, int(min(h, w) * radius_ratio))
    core = (alpha > 0.5).astype(np.uint8)
    outer = cv2.dilate(core, np.ones((r * 2 + 1, r * 2 + 1), np.uint8)) - core
    if outer.sum() == 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ring = cv2.dilate(core, np.ones((r * 6 + 1, r * 6 + 1), np.uint8)) > 0
    ring &= ~(outer > 0)
    if ring.sum() < 50:
        return None
    bg_level = float(np.median(gray[ring]))
    darkness = np.clip(bg_level - gray, 0, 1) / max(bg_level, 1e-3)
    a = darkness * (outer > 0) * 1.35
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), max(1.0, r * 0.35))
    a = np.clip(a, 0, 0.85)
    if (a > 0.06).mean() < 0.0008:
        return None
    rgba = np.zeros((*gray.shape, 4), np.uint8)
    rgba[..., :3] = img
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return rgba


# ----------------------------------------------------------------------------
# 8. PSD 写出
# ----------------------------------------------------------------------------


@dataclass
class LayerSpec:
    name: str
    rgba: np.ndarray
    blend: str = "NORMAL"
    opacity: int = 255
    note: str = ""
    left: int = 0          # rgba 在画布中的原点
    top: int = 0


def write_psd(specs: list[LayerSpec], size: tuple, out_path: str):
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import BlendMode

    mode_map = {m.name: m for m in BlendMode}
    psd = PSDImage.new(mode="RGB", size=size, depth=8)
    manifest = []

    for spec in specs:                                   # 自下而上追加
        cropped = crop_rgba(spec.rgba)
        if cropped is None:
            log(f"  跳过空层：{spec.name}")
            continue
        img_rgba, dx, dy = cropped
        left, top = spec.left + dx, spec.top + dy
        layer = PixelLayer.frompil(Image.fromarray(img_rgba, "RGBA"), psd, "layer", top=top, left=left)
        layer.name = spec.name                            # 中文名走 luni 标签，PS 里正常显示
        layer.opacity = int(spec.opacity)
        try:
            layer.blend_mode = mode_map.get(spec.blend, BlendMode.NORMAL)
        except Exception:
            layer.blend_mode = BlendMode.NORMAL
        psd.append(layer)
        manifest.append({
            "name": spec.name, "blend": spec.blend,
            "opacity": round(spec.opacity / 255.0, 3),
            "left": int(left), "top": int(top),
            "width": int(img_rgba.shape[1]), "height": int(img_rgba.shape[0]),
            "note": spec.note,
        })
        log(f"  + {spec.name}  {img_rgba.shape[1]}×{img_rgba.shape[0]}  @({left},{top})  {spec.blend}")

    d = os.path.dirname(os.path.abspath(out_path))
    if d:
        os.makedirs(d, exist_ok=True)
    psd.save(out_path)
    return manifest


# ----------------------------------------------------------------------------
# 9. 主流程
# ----------------------------------------------------------------------------


@dataclass
class Options:
    mode: str = "auto"
    blocks: int = 8
    min_block_ratio: float = 0.004
    subject: str = "auto"
    bg_plate: bool = True
    shadow: bool = True
    lines: bool = False
    text: bool = True
    photo_text: bool = False
    merge_similar: float = 7.0
    freq: bool = False
    flat_blocks: bool = False
    freq_radius: float = 0.0
    max_side: int = 6000
    preview: bool = True
    dump_layers: bool = False
    vertical: bool = True
    recolor: list = field(default_factory=list)
    palette_from: str = ""
    text_invert: bool = True


def design_features(img: np.ndarray):
    """返回 (噪声中位数, 大片平坦区占比, 边缘密度)。"""
    small, _ = fit_max_side(img, 420)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    noise = float(np.median(np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.5))))
    local_var = cv2.blur(gray * gray, (9, 9)) - cv2.blur(gray, (9, 9)) ** 2
    flat = float((np.sqrt(np.maximum(local_var, 0)) < 1.2).mean())
    edge = float((cv2.Canny(small, 60, 140) > 0).mean())
    return noise, flat, edge


def detect_mode(img: np.ndarray) -> str:
    noise, flat, edge = design_features(img)
    log(f"  特征：噪声 {noise:.2f} / 平坦区 {flat*100:.0f}% / 边缘 {edge*100:.1f}%")
    return "design" if (noise <= 0.24 and flat >= 0.55) else "photo"


def convert(src: str, out_psd: str, opt: Options) -> dict:
    t0 = time.time()
    img = load_image(src)
    h, w = img.shape[:2]
    log(f"读入 {os.path.basename(src)}  {w}×{h}")

    work, scale = fit_max_side(img, opt.max_side)
    if scale != 1.0:
        log(f"超过 {opt.max_side}px，缩到 {work.shape[1]}×{work.shape[0]} 处理")
    wh, ww = work.shape[:2]

    mode = opt.mode if opt.mode != "auto" else detect_mode(work)
    log(f"拆分模式：{mode}")

    is_photo = mode == "photo"
    info = {"source": os.path.abspath(src), "size": [ww, wh], "mode": mode, "layers": []}
    specs: list[LayerSpec] = []

    # ---- 文字（先检测，后面从底图里挖掉）----
    text_boxes = []
    do_text = opt.text and (not is_photo or opt.photo_text)
    if do_text:
        log("定位文字 …")
        text_boxes = detect_text_boxes(work, vertical=opt.vertical)
        if is_photo:                                    # 实拍图：大框切成真行，抹字才收得住
            text_boxes = [b for box in text_boxes for b in _split_text_rows(work, box)]
        info["text_count"] = len(text_boxes)

    base_img = work
    if text_boxes:
        log(f"把 {len(text_boxes)} 处文字从底图里挖掉 …")
        if is_photo:
            base_img, _ = remove_text_photo(work, text_boxes)
        else:
            base_img, _ = remove_text(work, text_boxes)

    # ---- 主体 ----
    alpha = None
    want_subject = opt.subject == "on" or (opt.subject == "auto" and mode != "blocks")
    if want_subject and mode != "photo" and border_uniformity(base_img) > 18.0:
        log("背景不干净（有渐变/图案），设计稿不做主体抠像")
        want_subject = False
    if want_subject:
        log("抠主体 …")
        res = segment_subject(base_img)
        ok = True if opt.subject == "on" else looks_like_isolatable(base_img, res, mode)
        if ok and res.area_ratio > 0.02:
            alpha = res.alpha
            info["subject_area_ratio"] = round(res.area_ratio, 3)
            log(f"  主体占画面 {res.area_ratio*100:.1f}%（{res.method}）")
        else:
            log(f"  未检出可分离主体（占比 {res.area_ratio*100:.1f}%），跳过主体层")

    # ---- 背景底图（去掉文字、去掉主体后的干净版）----
    plate = make_background_plate(base_img, alpha) if (opt.bg_plate or alpha is not None) else base_img
    if opt.bg_plate:
        log("生成补全底图 …")
        rgba = np.zeros((wh, ww, 4), np.uint8)
        rgba[..., :3] = plate
        rgba[..., 3] = 255
        specs.append(LayerSpec("00_背景底图(补全)", rgba, note="主体和文字已挖掉并内容填充，可直接换色/换图"))

    # ---- 色块 ----
    do_blocks = mode in ("design", "blocks") or (mode == "photo" and alpha is None and opt.blocks > 0)
    applied: list = []          # 换过色的色块：(mask, 旧色, 新色)，给文字自动反色当背景参考
    if do_blocks:
        k = choose_k(plate, opt.blocks)
        log(f"拆色块（k={k}）…")
        blocks = segment_blocks(plate, k, opt.min_block_ratio)
        blocks = merge_similar_blocks(blocks, opt.merge_similar)
        info["block_count"] = len(blocks)
        # ---- 参考配色：拿"实际要输出的色块主色"去对参考图的主色，一一配对 ----
        if opt.palette_from:
            try:
                ref_img = load_image(opt.palette_from)
                src_pal = [(b.color, b.area / float(wh * ww)) for b in blocks]
                ref_pal = extract_palette(ref_img, max(4, min(8, opt.blocks)))
                table = build_recolor_map(src_pal, ref_pal)
                if table:
                    opt.recolor = table
                    txt = recolor_to_text(table)
                    info["recolor"] = txt
                    log(f"参考配色（{os.path.basename(opt.palette_from)}）：{txt}")
            except Exception as e:                              # noqa: BLE001
                log(f"  参考配色读取失败：{e}")
        for b in blocks:
            rgba = np.zeros((wh, ww, 4), np.uint8)
            color = b.color
            new = lookup_recolor(opt.recolor, color)
            if new:
                applied.append((b.mask, color, new))
            if opt.flat_blocks:
                rgba[..., :3] = np.array(new if new else color, np.uint8)
                m = b.mask
            else:
                src = plate.astype(np.int16)
                if new:
                    # 整体平移色相：保留原图的明暗起伏和纹理，只换主色
                    src = np.clip(src + (np.array(new, np.int16) - np.array(color, np.int16)), 0, 255)
                rgba[..., :3] = src.astype(np.uint8)
                m = cv2.GaussianBlur(b.mask, (3, 3), 0)
            rgba[..., 3] = (np.clip(m, 0, 1) * 255).astype(np.uint8)
            hexc = "#%02X%02X%02X" % tuple(new if new else color)
            old_hex = "#%02X%02X%02X" % color
            note = f"面积 {b.area/(wh*ww)*100:.1f}%，主色 {hexc}"
            if new:
                note += f"（由 {old_hex} 换成 {hexc}）"
            specs.append(LayerSpec(f"01_色块{b.index:02d} {hexc}", rgba, note=note))

    # ---- 频率分离 ----
    if opt.freq:
        log("频率分离（光影 / 细节）…")
        r = opt.freq_radius or max(2.0, min(wh, ww) * 0.006)
        low, high = frequency_split(work, r)
        lo = np.zeros((wh, ww, 4), np.uint8)
        lo[..., :3] = (low * 255).astype(np.uint8)
        lo[..., 3] = 255
        specs.append(LayerSpec("02_低频_光影", lo, note=f"高斯半径 {r:.1f}px，调色/去脏点在这一层"))
        hi = np.zeros((wh, ww, 4), np.uint8)
        hi[..., :3] = (high * 255).astype(np.uint8)
        hi[..., 3] = 255
        specs.append(LayerSpec("03_高频_细节", hi, blend="LINEAR_LIGHT",
                               note="线性光混合，修瑕疵/加质感在这一层"))

    # ---- 主体层 ----
    if alpha is not None:
        rgba = np.zeros((wh, ww, 4), np.uint8)
        rgba[..., :3] = base_img if text_boxes else work
        rgba[..., 3] = (alpha * 255).astype(np.uint8)
        specs.append(LayerSpec("04_主体(抠像)", rgba, note="独立主体，可单独移动/替换/加效果"))
        if opt.shadow:
            sh = extract_shadow(base_img, alpha)
            if sh is not None:
                specs.append(LayerSpec("05_投影", sh, blend="MULTIPLY", opacity=230,
                                       note="主体投影，正片叠底"))

    # ---- 线稿 ----
    if opt.lines and not is_photo:
        log("提取线稿 …")
        ln = extract_lines(plate, alpha)
        if (ln[..., 3] > 10).mean() > 0.002:
            specs.append(LayerSpec("06_线稿(正片叠底)", ln, blend="MULTIPLY", opacity=235,
                                   note="描线/边缘，可改颜色和浓度"))

    # ---- 文字层 ----
    bg_after = None
    if text_boxes and applied and opt.text_invert:
        # 换色后的背景长什么样，用来判断文字还看不看得清
        bg_after = plate.astype(np.float32)
        for mask, old, new in applied:
            d = np.array(new, np.float32) - np.array(old, np.float32)
            bg_after[mask > 0.5] += d
        bg_after = np.clip(bg_after, 0, 255)

    if text_boxes:
        for i, box in enumerate(text_boxes, 1):
            if is_photo:
                rgba, _, (ox, oy) = text_patch_photo(work, box)
            else:
                rgba, _, (ox, oy) = text_patch(work, box)
            if (rgba[..., 3] > 8).sum() < 60:
                continue
            note = f"区域 {box[2]}×{box[3]} @({box[0]},{box[1]})，改字直接在这层改"
            if bg_after is not None:
                core = rgba[..., 3] > 128
                if core.sum() > 40:
                    tcol = rgba[core][:, :3].mean(axis=0)
                    x, y, bw_, bh_ = box
                    sub = bg_after[max(0, y):y + bh_, max(0, x):x + bw_].reshape(-1, 3)
                    if sub.size:
                        bcol = np.median(sub, axis=0)
                        lt = 0.299 * tcol[0] + 0.587 * tcol[1] + 0.114 * tcol[2]
                        lb = 0.299 * bcol[0] + 0.587 * bcol[1] + 0.114 * bcol[2]
                        if abs(lt - lb) < 60:              # 换色后字和底色糊在一起了
                            target = np.array([0, 0, 0] if lb > 128 else [255, 255, 255], np.float32)
                            shift = target - tcol
                            rgba[..., :3] = np.clip(rgba[..., :3].astype(np.float32) + shift,
                                                    0, 255).astype(np.uint8)
                            note += f"；底色变成 {'浅' if lb > 128 else '深'}色，文字已自动反色"
                            log(f"  文字{i:02d} 自动反色（原字亮度 {lt:.0f} / 新底 {lb:.0f}）")
            specs.append(LayerSpec(f"07_文字{i:02d}", rgba, left=ox, top=oy, note=note))

    # ---- 写出 ----
    log(f"写出 PSD（{len(specs)} 层）…")
    info["layers"] = write_psd(specs, (ww, wh), out_psd)
    info["elapsed_sec"] = round(time.time() - t0, 2)

    base = os.path.splitext(out_psd)[0]
    if opt.preview:
        # 用 PIL 写，cv2.imwrite 在 Windows 上写中文路径会静默失败
        Image.fromarray(work).save(base + "_预览.png")
    if opt.dump_layers:
        d = base + "_图层"
        os.makedirs(d, exist_ok=True)
        for i, s in enumerate(specs):
            c = crop_rgba(s.rgba)
            if c is None:
                continue
            im, _, _ = c
            safe = "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in s.name)
            Image.fromarray(im, "RGBA").save(os.path.join(d, f"{i+1:02d}_{safe}.png"))
    with open(base + "_图层清单.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    log(f"完成 → {out_psd}  ({info['elapsed_sec']}s, {os.path.getsize(out_psd)/1048576:.1f} MB)")
    return info


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="jpg2psd",
        description="把 JPG/PNG 图片拆成可编辑的多层 PSD（主体/背景/色块/线稿/文字/光影）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例：python jpg2psd.py 海报.jpg --mode design --blocks 10 --dump-layers",
    )
    p.add_argument("input", help="图片文件，或目录（配合 --batch）")
    p.add_argument("-o", "--output", default=None, help="输出 .psd 路径；--batch 时为输出目录")
    p.add_argument("--mode", default="auto", choices=["auto", "design", "photo", "blocks", "subject"],
                   help="auto 自动判断 / design 设计稿 / photo 照片 / blocks 只拆色块 / subject 只拆主体与背景")
    p.add_argument("--blocks", type=int, default=8, help="色块层数上限，默认 8")
    p.add_argument("--min-block", type=float, default=0.004, help="色块最小面积占比，默认 0.004")
    p.add_argument("--subject", default="auto", choices=["auto", "on", "off"], help="是否抠主体，默认 auto")
    p.add_argument("--no-bg-plate", action="store_true", help="不生成补全底图")
    p.add_argument("--no-shadow", action="store_true", help="不生成投影层")
    p.add_argument("--lines", action="store_true", help="额外加一层线稿/描线（正片叠底）")
    p.add_argument("--merge-similar", type=float, default=7.0,
                   help="颜色接近到这个程度（Lab 距离）的色块合并成一层，默认 7；0=不合并")
    p.add_argument("--no-text", action="store_true", help="不生成文字层")
    p.add_argument("--freq", action="store_true", help="加频率分离层（低频光影 + 高频细节，照片精修用）")
    p.add_argument("--flat-blocks", action="store_true", help="色块层填纯色，而不是保留原图纹理")
    p.add_argument("--freq-radius", type=float, default=0.0, help="频率分离半径（像素），0=自动")
    p.add_argument("--max-side", type=int, default=6000, help="处理时最长边上限，默认 6000；0=不限制")
    p.add_argument("--no-preview", action="store_true", help="不输出预览图")
    p.add_argument("--dump-layers", action="store_true", help="额外把每层导出成 PNG，方便检查")
    p.add_argument("--no-vertical", action="store_true", help="不检测竖排文字（默认会检测）")
    p.add_argument("--recolor", default="", metavar="旧=新,旧=新",
                   help='一键换配色，如 "#214585=#1B6E5A,#D64A39=#E4572E"，色块层按主色匹配后整体换色')
    p.add_argument("--palette-from", default="", metavar="参考图",
                   help="给一张风格参考图，自动吸取它的配色并换到这张图上（会打印等价的 --recolor）")
    p.add_argument("--photo-text", action="store_true",
                   help="照片模式下也提取画面上叠加的文字（电商主图/带文案的实拍图用这个）")
    p.add_argument("--no-text-invert", action="store_true",
                   help="换配色后不做文字自动反色（默认会：底色被换成浅色时白字自动变深字）")
    p.add_argument("--batch", action="store_true", help="把输入目录里所有图片都拆一遍")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    opt = Options(
        mode=args.mode, blocks=args.blocks, min_block_ratio=args.min_block,
        subject=args.subject, bg_plate=not args.no_bg_plate, shadow=not args.no_shadow,
        lines=args.lines, text=not args.no_text, freq=args.freq, merge_similar=args.merge_similar,
        flat_blocks=args.flat_blocks, freq_radius=args.freq_radius,
        max_side=args.max_side, preview=not args.no_preview, dump_layers=args.dump_layers,
        vertical=not args.no_vertical, recolor=parse_recolor(args.recolor),
        palette_from=args.palette_from, text_invert=not args.no_text_invert,
        photo_text=args.photo_text,
    )

    if args.batch:
        src_dir = args.input
        if not os.path.isdir(src_dir):
            log(f"错误：--batch 需要目录，收到 {src_dir}")
            return 2
        out_dir = args.output or os.path.join(src_dir, "_psd")
        os.makedirs(out_dir, exist_ok=True)
        files = [f for f in sorted(os.listdir(src_dir)) if os.path.splitext(f)[1].lower() in IMAGE_EXT]
        if not files:
            log("目录里没有可用图片")
            return 1
        log(f"批处理 {len(files)} 张 → {out_dir}")
        for f in files:
            name = os.path.splitext(f)[0]
            try:
                convert(os.path.join(src_dir, f), os.path.join(out_dir, name + ".psd"), opt)
            except Exception as e:                        # 单张失败不影响其他
                log(f"  失败：{f} → {e}")
        return 0

    src = args.input
    if not os.path.isfile(src):
        log(f"错误：找不到文件 {src}")
        return 2
    out = args.output
    if not out:
        out = os.path.splitext(src)[0] + ".psd"
    elif os.path.isdir(out):
        out = os.path.join(out, os.path.splitext(os.path.basename(src))[0] + ".psd")

    convert(src, out, opt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
