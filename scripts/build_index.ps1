# 离线构建法律知识库向量索引（PowerShell）
# 使用双 GPU 并行向量化，预计约 40 分钟完成
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

Write-Host "Starting Law Knowledge Base Index Build..." -ForegroundColor Green
Write-Host "Data: 15,000+ cases + 3,000+ statutes" -ForegroundColor Yellow
Write-Host "GPU: 2x RTX 5060 Ti (parallel encoding)" -ForegroundColor Yellow
Write-Host ""

conda run -n lang python -m src.rag.build_index

Write-Host ""
Write-Host "Build complete." -ForegroundColor Green
