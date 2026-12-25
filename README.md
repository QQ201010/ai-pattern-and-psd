# ai-pattern-and-psd

两个可直接跑在本地 Python 上的图像处理技能（Doubao / Claude 等 Agent 的 Skill 格式）：

| 技能 | 干什么 | 入口脚本 |
|---|---|---|
| [`ai-pattern-rearrange`](skills/ai-pattern-rearrange/SKILL.md) | 把带边框的重复花纹 `.ai` 图稿按新尺寸重建，花型、珠子、边框保持原始尺寸不变形；也能把 JPG/PNG 转成 300 PPI 的 AI 兼容文件 | `build_frame_ai.py`、`batch_build.py`、`build_wave_ai.py`、`image_to_ai.py` |
| [`jpg-to-psd`](skills/jpg-to-psd/SKILL.md) | 把压平的 JPG/PNG 拆成可编辑多层 PSD：色块、文字、主体、投影、线稿分别成层；实拍场景图可走"每个物体一层"的物体拆分路线 | `jpg2psd.py`、`objects2psd.py` |

两者都是**纯本地运行**：不联网、不下模型、不上传素材。

## 目录结构

```
skills/
  ai-pattern-rearrange/
    SKILL.md                 # 技能说明：图稿的图层栈、重建规则、验收方法
    requirements.txt
    scripts/
      build_frame_ai.py      # 直边矩形相框 + 重复碎花：按新尺寸重建 .ai
      batch_build.py         # 批量出多个尺寸（cm）
      build_wave_ai.py       # 波浪 / 扇贝曲边花边路线
      image_to_ai.py         # JPG/PNG → .ai（嵌入位图 + 矢量描摹两版）
  jpg-to-psd/
    SKILL.md                 # 技能说明：图层顺序、参数含义、已知限制
    requirements.txt
    install.ps1 / install.sh # 装到豆包 .user_skills 目录
    scripts/
      jpg2psd.py             # 设计稿 / 照片 / 纯色块 / 主体 四种拆层路线
      objects2psd.py         # 按布局 JSON 把逐物体生成图拼成 PSD
    samples/
      示例_物体拆分布局.json   # objects2psd.py 的布局示例
      make_test_images.py    # 生成自检用的测试图
      make_style_ref.py      # 生成风格参考图（给 --palette-from 用）
```

仓库里不放二进制样例（`.psd` / `.png` / `.jpg`），样例用 `samples/make_test_images.py` 现生成，避免仓库被几十 MB 的产物撑大。

## 效果（下图由本仓库脚本真实跑出，不是示意稿）

**JPG 海报 → 可编辑多层 PSD**，拆完再合成回来，与原始 JPG 平均像素差 0.39/255：

![海报拆层前后对比](docs/img/psd-poster-before-after.png)

**拆出来的每一层**（左下→右上：背景底图 → 色块 → 主体 → 投影 → 每行文字）：

![海报图层](docs/img/psd-poster-layers.png)

**商品图走主体抠像路线**，主体 / 投影 / 背景底图各自成层，平均像素差 0.48/255：

![商品图拆层前后对比](docs/img/psd-product-before-after.png)

![商品图图层](docs/img/psd-product-layers.png)

**JPG / PNG → Illustrator 兼容 `.ai`**：同一张图同时出嵌入位图版（保原像素）和矢量描摹版（放大不掉线、纹理简化）：

![JPG 转 AI](docs/img/jpg-to-ai.png)

> 效果图在 `docs/img/`，由 `_demo/run_demo.py` 那套流程生成：先跑 `make_test_images.py` 造测试素材，再跑 `jpg2psd.py` / `image_to_ai.py`，最后把原图、合成图、逐层缩略拼到一起。

## 安装

### 1. 依赖

```bash
# jpg-to-psd（拆 PSD）
python -m pip install -r skills/jpg-to-psd/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# ai-pattern-rearrange（改 .ai 尺寸）
python -m pip install -r skills/ai-pattern-rearrange/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

Python 3.10+。`jpg-to-psd` 只用 `opencv-python-headless` / `numpy` / `pillow` / `psd-tools` 这套经典算法，不用 onnxruntime 系方案（rembg / rapidocr 在部分 Windows + Python 3.13 上 import 就崩）。

### 2. 装成技能（可选）

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File skills\jpg-to-psd\install.ps1
```

```bash
# macOS / Linux
bash skills/jpg-to-psd/install.sh
```

只是手工装的话，把对应目录整个丢进 `.user_skills\`（Windows：`%LOCALAPPDATA%\Doubao\User Data\Default\.doubao\agent_mode\workspace\.user_skills\`）即可，没有额外注册步骤。

## 用法

### jpg-to-psd：JPG → 多层 PSD

```bash
python skills/jpg-to-psd/scripts/jpg2psd.py 海报.jpg                    # 输出 海报.psd
python skills/jpg-to-psd/scripts/jpg2psd.py ./图片目录 --batch -o ./out  # 批量
python skills/jpg-to-psd/scripts/jpg2psd.py 商品图.jpg --subject on --no-text
python skills/jpg-to-psd/scripts/jpg2psd.py 照片.jpg --mode photo --freq
python skills/jpg-to-psd/scripts/jpg2psd.py 海报.jpg --recolor "#214585=#0F5C4A,#D64A39=#E4572E"
python skills/jpg-to-psd/scripts/jpg2psd.py 海报.jpg --palette-from 风格参考.jpg
```

产物：`xxx.psd` + `xxx_预览.png` + `xxx_图层清单.json`；加 `--dump-layers` 再把每层导出成 PNG。

图层从下往上：`00_背景底图(补全)` → `01_色块NN #RRGGBB` → `02/03_频率分离` → `04_主体(抠像)` → `05_投影` → `06_线稿` → `07_文字NN`。文字层是**像素文字层**（能移动、改色、换字体重打，但不是 PS 的可编辑文字对象）。

### ai-pattern-rearrange：改 .ai 尺寸 / JPG→AI

```powershell
python skills\ai-pattern-rearrange\scripts\build_frame_ai.py `
  --source "C:\path\design.ai" --out "C:\path\design 60x140.ai" `
  --width-mm 600 --height-mm 1400
```

```powershell
python skills\ai-pattern-rearrange\scripts\batch_build.py `
  --source "C:\path\design.ai" --outdir "C:\path\out" `
  --name-prefix "FT-Z01-沐初" --sizes "60x140,65x120,70x70"
```

```powershell
python skills\ai-pattern-rearrange\scripts\image_to_ai.py `
  --input "C:\path\photo.jpg" --out "C:\path\photo.ai" `
  --width-mm 1800 --height-mm 1400 --ppi 300 --mode both
```

核心思路写在 `SKILL.md` 里：花纹不是缩放出来的，而是复用源文件的 `/P0` 平铺图案、`/Fm0` 内圈图形和全部珠子路径块，只改画板与矩形尺寸，并把图案 `/Matrix` 的平移量按新高度补偿，所以新尺寸永远是原图的"裁切"，不是"重排"。

### 验收

- `jpg-to-psd`：`python samples/make_test_images.py` 生成测试图 → 跑一遍 → 合成图与原始图比较，`mean < 1`（实测设计稿约 0.3/255，照片类约 0.1）算过。
- `ai-pattern-rearrange`：以源文件原始尺寸重建一份自测，渲染后与源图比较灰度差，约 3–5 个灰度级算过；20+ 说明图层栈或珠子串写错了。

## 已知限制

- `ai-pattern-rearrange` 的直边矩形相框路线不适用波浪 / 扇贝 / 异形曲边边框，曲边走 `build_wave_ai.py`，且该路线不做"不变形"保证。
- `jpg-to-psd` 的文字检测对艺术字、极细字、与背景同色的字会漏检（漏检的字留在底图上，不丢）；色块层是"近似色分区"，渐变和噪点拆不开。
- 物体拆分路线里的物体是生成模型**重绘**的，遮挡处是合理想象，不是原像素。

## License

MIT，见 [LICENSE](LICENSE)。
