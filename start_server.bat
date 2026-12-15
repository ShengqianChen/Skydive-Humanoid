@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

for %%P in (".venv\Scripts\python.exe" "python" "py") do (
    %%P -B -c "import mujoco, onnxruntime, numpy, PIL" >nul 2>&1
    if not errorlevel 1 (
        %%P -B -u server.py --host 127.0.0.1 --port 0 --open-browser
        goto done
    )
)

echo [ERROR] 未找到已安装依赖的 Python 环境。
echo 请在项目目录执行 python -m pip install -r requirements.txt
pause
exit /b 1

:done
if errorlevel 1 pause
