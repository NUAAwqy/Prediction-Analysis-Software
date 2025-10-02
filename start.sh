#!/bin/bash

echo "========================================"
echo "故障诊断与寿命预测分析系统"
echo "========================================"
echo ""

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到Python3，请先安装Python 3.8+"
    exit 1
fi

echo "Python版本:"
python3 --version

# 检查依赖
echo ""
echo "正在检查依赖包..."
if ! python3 -c "import flask" 2>/dev/null; then
    echo "正在安装依赖包..."
    pip3 install -r requirements.txt
    if [ $? -ne 0 ]; then
        echo "错误: 依赖包安装失败"
        exit 1
    fi
fi

# 启动系统
echo ""
echo "正在启动系统..."
echo "访问地址: http://localhost:5000"
echo "按 Ctrl+C 停止服务器"
echo ""

python3 backend/app.py 