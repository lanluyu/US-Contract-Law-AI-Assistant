# RAG 知识库评测工具启动脚本
# 用法：
#   .\scripts\eval.ps1                              # 全量评测
#   .\scripts\eval.ps1 --suite coverage             # 仅覆盖率测试
#   .\scripts\eval.ps1 --suite perf --perf-repeats 10
#   .\scripts\eval.ps1 --collection cases_contract
#   .\scripts\eval.ps1 --query "contract formation" --collection statutes_contract

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "$PSScriptRoot\.."

Set-Location "$PSScriptRoot\.."

conda run -n lang --no-capture-output python -m tests.rag_eval @args
