# =============================================================================
# Beyond Detection Parity -- one-shot environment setup
# Idempotent: safe to re-run at any time.
#
# Steps:
#   1. Create .venv
#   2. Upgrade pip/setuptools/wheel
#   3. Install PyTorch with CUDA (cu128 -> cu124 -> cu121 -> CPU fallback)
#   4. Install pinned deps from requirements.txt
#   5. Install ultralytics
#   6. Install bdp package in editable mode
#   7. Run test suite
#
# Usage (from project root):
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
# =============================================================================

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

Write-Host ""
Write-Host "=== Beyond Detection Parity: environment setup ===" -ForegroundColor Cyan
Write-Host "Root: $root"
Write-Host ""

# ---------------------------------------------------------------------------
# 1. Virtual environment
# ---------------------------------------------------------------------------
$venvPath = Join-Path $root ".venv"
$pip = Join-Path $venvPath "Scripts\pip.exe"
$py  = Join-Path $venvPath "Scripts\python.exe"

if (Test-Path $venvPath) {
    Write-Host "[1/7] .venv already exists -- skipping creation." -ForegroundColor Yellow
} else {
    Write-Host "[1/7] Creating .venv ..." -ForegroundColor Green
    python -m venv $venvPath
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed." }
}

# ---------------------------------------------------------------------------
# 2. Upgrade base tooling
# ---------------------------------------------------------------------------
Write-Host "[2/7] Upgrading pip / setuptools / wheel ..." -ForegroundColor Green
# Must invoke via 'python -m pip' for pip to self-upgrade in Python 3.12+
& $py -m pip install --upgrade pip setuptools wheel --quiet
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

# ---------------------------------------------------------------------------
# 3. PyTorch with CUDA
#    Tries CUDA wheels newest-first; verifies GPU is actually accessible.
#    Falls back to CPU-only if all CUDA wheels fail or return no GPU.
# ---------------------------------------------------------------------------
Write-Host "[3/7] Installing PyTorch (CUDA) ..." -ForegroundColor Green

$torchInstalled = $false
$cudaWheels = @("cu128", "cu124", "cu121")

foreach ($cuver in $cudaWheels) {
    Write-Host "  Trying: https://download.pytorch.org/whl/$cuver"
    & $py -m pip install torch torchvision torchaudio `
        --index-url "https://download.pytorch.org/whl/$cuver" `
        --quiet
    if ($LASTEXITCODE -eq 0) {
        $cudaOk = & $py -c "import torch; print(torch.cuda.is_available())" 2>$null
        if ($cudaOk -eq "True") {
            Write-Host "  CUDA verified with $cuver." -ForegroundColor Green
            $torchInstalled = $true
            break
        } else {
            Write-Host "  $cuver installed but CUDA not available -- trying next." -ForegroundColor Yellow
        }
    }
}

if (-not $torchInstalled) {
    Write-Host "  All CUDA wheels failed. Installing CPU-only torch." -ForegroundColor Red
    Write-Host "  WARNING: Phase 2 GPU training will not be available." -ForegroundColor Red
    & $py -m pip install torch torchvision torchaudio --quiet
    if ($LASTEXITCODE -ne 0) { throw "torch (CPU) install failed." }
}

# ---------------------------------------------------------------------------
# 4. Pinned dependencies
# ---------------------------------------------------------------------------
Write-Host "[4/7] Installing requirements.txt ..." -ForegroundColor Green
& $py -m pip install -r (Join-Path $root "requirements.txt") --quiet
if ($LASTEXITCODE -ne 0) { throw "requirements.txt install failed." }

# ---------------------------------------------------------------------------
# 5. Ultralytics (must follow torch)
# ---------------------------------------------------------------------------
Write-Host "[5/7] Installing ultralytics ..." -ForegroundColor Green
& $py -m pip install "ultralytics>=8.0.0" --quiet
if ($LASTEXITCODE -ne 0) { throw "ultralytics install failed." }

# ---------------------------------------------------------------------------
# 6. Editable package install
# ---------------------------------------------------------------------------
Write-Host "[6/7] Installing bdp package (editable) + dev tools ..." -ForegroundColor Green
& $py -m pip install -e $root --quiet
if ($LASTEXITCODE -ne 0) { throw "bdp editable install failed." }
& $py -m pip install -r (Join-Path $root "requirements-dev.txt") --quiet
if ($LASTEXITCODE -ne 0) { throw "dev requirements install failed." }

# ---------------------------------------------------------------------------
# 7. Test suite
# ---------------------------------------------------------------------------
Write-Host "[7/7] Running test suite ..." -ForegroundColor Green
& $py -m pytest (Join-Path $root "tests") -v --tb=short
$testExit = $LASTEXITCODE

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "=== Version summary ===" -ForegroundColor Cyan

# Single-quoted here-string: PowerShell does NOT expand $ or {} inside it.
# The Python code itself handles all formatting.
$verScript = @'
import sys
try:
    import torch
    cuda_str = torch.version.cuda if torch.cuda.is_available() else "N/A"
    gpu_str  = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    vram_gb  = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0
    print(f"torch      : {torch.__version__}  (CUDA {cuda_str})")
    print(f"GPU        : {gpu_str}  ({vram_gb} GB)")
except ImportError:
    print("torch      : NOT INSTALLED")
try:
    import ultralytics; print(f"ultralytics: {ultralytics.__version__}")
except ImportError:
    print("ultralytics: NOT INSTALLED")
import numpy;     print(f"numpy      : {numpy.__version__}")
import pandas;    print(f"pandas     : {pandas.__version__}")
import scipy;     print(f"scipy      : {scipy.__version__}")
import matplotlib; print(f"matplotlib : {matplotlib.__version__}")
print(f"Python     : {sys.version.split()[0]}")
'@

& $py -c $verScript

Write-Host ""
if ($testExit -eq 0) {
    Write-Host "All tests passed. Environment is ready." -ForegroundColor Green
} else {
    Write-Host "Some tests failed (exit $testExit). Check output above." -ForegroundColor Red
}
Write-Host ""
Write-Host "To activate the environment:"
Write-Host "  powershell -ExecutionPolicy Bypass -NoExit -Command .\.venv\Scripts\Activate.ps1"
Write-Host ""
