# Run the US Law AI Assistant (PowerShell)
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

Write-Host "Starting US Law AI Assistant..." -ForegroundColor Green
conda run -n lang python -m uvicorn src.main:app `
    --host 0.0.0.0 `
    --port 8010 `
    --reload `
    --log-level info
