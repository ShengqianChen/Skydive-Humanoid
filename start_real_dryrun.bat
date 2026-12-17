@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_CMD="
where python >nul 2>&1
if %errorlevel%==0 (
    python -c "import mujoco, onnxruntime, numpy, PIL" >nul 2>&1
    if %errorlevel%==0 set "PY_CMD=python"
)
if "%PY_CMD%"=="" (
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3 -c "import mujoco, onnxruntime, numpy, PIL" >nul 2>&1
        if %errorlevel%==0 set "PY_CMD=py -3"
    )
)
if "%PY_CMD%"=="" (
    echo [ERROR] 未找到已安装依赖的 Python 环境，请先执行: pip install -r requirements.txt
    pause
    exit /b 1
)

echo [INFO] 启动真机后端 DRY-RUN 离线联调模式（不连接物理电机，Mock D435i 流）...
echo [INFO] 打开浏览器访问: http://127.0.0.1:8765/
%PY_CMD% server.py --backend real --dry-run --camera mock --hand-type mock --control-mode sdk_high --host 127.0.0.1 --port 8765 --open-browser
pause
