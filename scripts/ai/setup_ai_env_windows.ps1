# MedView AI environment setup (Windows PowerShell)
# Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File .\scripts\ai\setup_ai_env_windows.ps1
# Optional: -Torch cpu | cuda118 | cuda121 | cuda124 | skip
# Optional: -WithTotalSegmentator (adds the nnU-Net-based runtime)

param(
    [string]$Torch = "cuda121",
    [string]$Venv = ".venv-ai",
    [switch]$WithTotalSegmentator
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

Write-Host "=== MedView AI environment setup ===" -ForegroundColor Cyan
Write-Host "Project root: $Root"
Write-Host "Venv: $Venv"
Write-Host "Torch: $Torch"
Write-Host ""

if ($WithTotalSegmentator) {
    python scripts/ai/setup_ai_env.py --venv $Venv --torch $Torch --with-totalsegmentator
} else {
    python scripts/ai/setup_ai_env.py --venv $Venv --torch $Torch
}
if ($LASTEXITCODE -ne 0) { throw "Setup failed." }

Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
Write-Host "Activate with: $Venv\Scripts\Activate.ps1"
Write-Host "Check GPU:     python scripts\ai\check_gpu.py"
Write-Host "Start service: python scripts\ai\start_ai_service.py --host 127.0.0.1 --port 8765"
