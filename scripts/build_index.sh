#!/usr/bin/env bash
# 离线构建法律知识库向量索引
# 使用双 GPU 并行向量化，预计约 40 分钟完成
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "Starting Law Knowledge Base Index Build..."
echo "Data: 15,000+ cases + 3,000+ statutes"
echo "GPU: 2x RTX 5060 Ti (parallel encoding)"
echo ""

conda run -n lang python -m src.rag.build_index

echo ""
echo "Build complete."
