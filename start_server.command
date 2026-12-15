#!/bin/bash
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
echo "正在启动 G1 控制台，首次运行可能需要联网下载依赖。"
echo "请保持此窗口打开。结束时按 Control + C。"
if command -v uv >/dev/null 2>&1; then
    exec uv run --no-project --python 3.11 --with-requirements requirements.txt python -B -u server.py --host 127.0.0.1 --port 0 --open-browser
elif python3 -B -c 'import mujoco, numpy, onnxruntime, PIL' >/dev/null 2>&1; then
    exec python3 -B -u server.py --host 127.0.0.1 --port 0 --open-browser
fi
echo "请先安装 uv 或按照 README.md 安装 Python 依赖。"
exit 1
