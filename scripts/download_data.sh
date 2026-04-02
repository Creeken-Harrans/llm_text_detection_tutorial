#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KAGGLE_BIN="/home/Creeken/miniconda3/envs/pytorch/bin/kaggle"
export KAGGLE_CONFIG_DIR="/home/Creeken/.kaggle"

mkdir -p "${PROJECT_ROOT}/data/raw"

"${KAGGLE_BIN}" datasets metadata \
  prajwaldongre/llm-detect-ai-generated-vs-student-generated-text \
  -p "${PROJECT_ROOT}/data/raw"

cd "${PROJECT_ROOT}/data/raw"
"${KAGGLE_BIN}" datasets download \
  -d prajwaldongre/llm-detect-ai-generated-vs-student-generated-text

unzip -o llm-detect-ai-generated-vs-student-generated-text.zip
echo "数据已下载并解压到 ${PROJECT_ROOT}/data/raw"
