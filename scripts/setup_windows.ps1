# CaptureIQ3D Windows setup script
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# Requires: Python 3.11+ and internet access for pip installs.

param(
    [string]$Python = "python",
    [switch]$UseConda
)

$ErrorActionPreference = "Stop"

# Resolve project root (parent of the script directory).
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$root = Split-Path -Parent $scriptDir

if (-not $UseConda) {
    Write-Host "Creating virtual environment at $root\.venv ..."
    python -m venv "$root\.venv"
    & "$root\.venv\Scripts\Activate.ps1"
}

Write-Host "Installing runtime dependencies from requirements.txt ..."
python -m pip install -r "$root\requirements.txt"

Write-Host "Installing development/test dependencies from requirements-dev.txt ..."
python -m pip install -r "$root\requirements-dev.txt"

Write-Host "Setup complete. Launch with:"
Write-Host "  python -m captureiq   (from the repository root)"
Write-Host "or activate the environment and run: captureiq"
