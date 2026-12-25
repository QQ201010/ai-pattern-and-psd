# -*- coding: utf-8 -*-
"""生成回归测试图：一张设计稿海报 + 一张带投影的产品图。"""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = [
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]


def font(size):
    for f in FONTS:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    return ImageFont.load_default()


def poster(path):
    W, H = 1000, 1400
    img = Image.new("RGB", (W, H), (12, 30, 62))
    d = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=(int(10 + 40 * t), int(28 + 70 * t), int(70 + 110 * t)))
    d.ellipse([560, 120, 1060, 620], fill=(232, 176, 62))
    d.ellipse([640, 200, 980, 540], fill=(242, 236, 225))
    d.rounded_rectangle([80, 760, 700, 1010], radius=28, fill=(214, 74, 58))
    d.rounded_rectangle([120, 800, 660, 880], radius=14, fill=(250, 244, 232))
    d.text((90, 180), "秋季新品", font=font(120), fill=(255, 255, 255))
    d.text((92, 330), "全场低至 5 折", font=font(64), fill=(242, 200, 96))
    d.text((90, 450), "活动时间：10.01 - 10.07", font=font(40), fill=(226, 232, 240))
    d.text((150, 815), "限时抢购", font=font(52), fill=(20, 24, 36))
    d.text((92, 1060), "扫描下方二维码，立即参与", font=font(38), fill=(250, 250, 250))
    rng = np.random.default_rng(7)
    qr = (rng.integers(0, 2, (25, 25)) * 255).astype(np.uint8)
    qr = np.kron(qr, np.ones((8, 8))).astype(np.uint8)
    img.paste(Image.fromarray(255 - qr, "L").convert("RGB").resize((200, 200), Image.NEAREST), (90, 1150))
    img.save(path, quality=95)


def product(path):
    W, H = 1200, 900
    yy, xx = np.mgrid[0:H, 0:W]
    grad = (yy / H) * 0.6 + (xx / W) * 0.4
    base = np.array([247, 245, 241], np.float32)
    tint = np.array([212, 205, 194], np.float32)
    bg = base[None, None, :] * (1 - grad[..., None]) + tint[None, None, :] * grad[..., None]
    pil = Image.fromarray(bg.astype(np.uint8))
    d = ImageDraw.Draw(pil)

    cx, top, bot = 600, 210, 760
    body = [(cx - 120, top + 150), (cx + 120, top + 150), (cx + 140, bot - 40), (cx - 140, bot - 40)]
    d.polygon(body, fill=(58, 92, 148))
    d.rounded_rectangle([cx - 60, top, cx + 60, top + 170], radius=16, fill=(74, 110, 168))
    d.rounded_rectangle([cx - 70, top - 40, cx + 70, top + 20], radius=12, fill=(232, 226, 210))
    d.rounded_rectangle([cx - 130, bot - 130, cx + 130, bot - 40], radius=10, fill=(240, 196, 70))
    d.rounded_rectangle([cx - 100, top + 260, cx + 100, top + 420], radius=8, fill=(250, 248, 242))
    d.text((cx - 66, top + 285), "纯净水", font=font(46), fill=(30, 40, 60))
    d.text((cx - 78, top + 355), "550 ML", font=font(30), fill=(120, 120, 120))

    arr = np.array(pil).astype(np.float32)
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(body, fill=255)
    body_mask = cv2.GaussianBlur(np.array(m).astype(np.float32) / 255.0, (0, 0), 3)
    shade = np.clip(1.0 - ((xx - (cx - 40)) / 240.0) ** 2, 0.55, 1.18)
    arr = arr * (1 - body_mask * 0.35)[..., None] + arr * body_mask[..., None] * shade[..., None] * 0.95
    hl = np.exp(-(((xx - (cx - 55)) / 22.0) ** 2) - (((yy - 500) / 260.0) ** 2)) * body_mask
    arr = arr + hl[..., None] * 70

    sm = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sm).ellipse([cx - 190, bot - 70, cx + 200, bot + 30], fill=255)
    sm = sm.filter(ImageFilter.GaussianBlur(26))
    s = np.array(sm).astype(np.float32) / 255.0
    arr = arr * (1 - s[..., None] * 0.42)

    out = cv2.GaussianBlur(np.clip(arr, 0, 255).astype(np.uint8), (0, 0), 0.6)
    Image.fromarray(out).save(path, quality=95)


if __name__ == "__main__":
    poster(os.path.join(HERE, "test_poster.jpg"))
    product(os.path.join(HERE, "test_product.jpg"))
    print("ok")
