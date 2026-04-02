#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/Creeken/miniconda3/envs/pytorch/bin/python3.11"
KAGGLE_BIN="/home/Creeken/miniconda3/envs/pytorch/bin/kaggle"
export KAGGLE_CONFIG_DIR="/home/Creeken/.kaggle"

echo "[1/4] 环境检查"
"${PYTHON_BIN}" --version
"${KAGGLE_BIN}" datasets metadata \
  prajwaldongre/llm-detect-ai-generated-vs-student-generated-text \
  -p "${PROJECT_ROOT}/data/raw" >/dev/null

echo "[2/4] 下载数据"
"${PROJECT_ROOT}/scripts/download_data.sh"

echo "[3/4] 生成数据摘要与图表"
"${PYTHON_BIN}" -m src.analyze_data

echo "[4/4] 训练模型"
"${PYTHON_BIN}" -m src.train

echo "流程完成。"
