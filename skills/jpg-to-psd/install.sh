#!/usr/bin/env bash
# jpg-to-psd 安装脚本（macOS / Linux）
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
echo "==> Python: $($PY -V)"
$PY -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple >/dev/null 2>&1 || true
$PY -m pip install -r "$HERE/requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
DST="$HOME/.doubao/agent_mode/workspace/.user_skills/jpg-to-psd"
mkdir -p "$(dirname "$DST")"
rm -rf "$DST"; mkdir -p "$DST"
cp -R "$HERE/SKILL.md" "$HERE/scripts" "$HERE/samples" "$HERE/requirements.txt" "$HERE/install.sh" "$HERE/install.ps1" "$DST" 2>/dev/null || true
echo "==> 已安装到 $DST"
echo "==> 试跑：$PY \"$DST/scripts/jpg2psd.py\" \"$DST/samples/示例_海报.jpg\" -o /tmp/demo.psd"
