param(
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "Python launcher 'py' was not found. Install Python 3.11 and retry."
}

if (-not (Test-Path ".venv")) {
    py -3.11 -m venv .venv
}

$python = Join-Path ".venv" "Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install -r requirements.txt

if ($CpuOnly) {
    Write-Host "CPU-only setup complete."
} else {
    Write-Host "Environment setup complete. Install the CUDA-specific PyTorch build from pytorch.org if GPU acceleration is required."
}
