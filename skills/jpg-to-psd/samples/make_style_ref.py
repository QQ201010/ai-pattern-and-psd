"""生成一张"风格参考图"：米白底 + 深墨绿 + 焦糖橙，用来测 --palette-from。

用法：python make_style_ref.py 输出.jpg
"""
import sys

import cv2
import numpy as np

H, W = 1400, 1000
img = np.zeros((H, W, 3), np.uint8)
img[:] = (232, 226, 214)                      # 米白底
cv2.rectangle(img, (0, 0), (W, 240), (48, 62, 44), -1)      # 墨绿顶条
cv2.circle(img, (760, 520), 190, (60, 120, 190), -1)        # 焦糖橙圆
cv2.rectangle(img, (80, 760), (700, 1010), (52, 70, 52), -1)  # 墨绿块
cv2.rectangle(img, (110, 800), (670, 900), (232, 226, 214), -1)
# 轻微噪点，模拟真实 JPG
img = np.clip(img.astype(np.float32) + np.random.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
out = sys.argv[1] if len(sys.argv) > 1 else "style_ref.jpg"
cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(out)
print("saved", out)
