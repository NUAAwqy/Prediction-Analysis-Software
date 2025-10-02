@echo off
chcp 65001 >nul
echo ========================================
echo 故障诊断与寿命预测分析系统
echo ========================================
echo.

echo 正在检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到Python，请先安装Python 3.8+
    pause
    exit /b 1
)

echo.
echo 正在检查依赖包...
pip show flask >nul 2>&1
if errorlevel 1 (
    echo 正在安装依赖包...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo 错误: 依赖包安装失败
        pause
        exit /b 1
    )
)

echo.
echo 正在启动系统...
echo 访问地址: http://localhost:5000
echo 按 Ctrl+C 停止服务器
echo.
python backend/app.py
pause 