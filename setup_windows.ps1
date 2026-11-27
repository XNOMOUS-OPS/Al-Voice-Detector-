<#
.SYNOPSIS
    Sets up the local Windows Python virtual environment for Voice Clone Defense.
.DESCRIPTION
    Creates .venv with Python 3.12 (or 3.11), installs pinned dependencies from
    requirements.txt (preserving NumPy 1.26.4 for PyTorch CPU compatibility),
    and explains how to acquire the AASIST-L checkpoint and local demo audio.
#>

[CmdletBinding()]
param(
    [switch]$FetchModel,
    [switch]$AcquireDemo
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Resolve-Python {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($ver in @("-3.12", "-3.11")) {
            try {
                $out = & py $ver -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $out) {
                    return @("py", $ver)
                }
            } catch {
            }
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $verStr = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if ($LASTEXITCODE -eq 0 -and ($verStr -eq "3.12" -or $verStr -eq "3.11")) {
            return @("python")
        }
        Write-Warning "Found 'python' ($verStr), but Python 3.11 or 3.12 is recommended for the pinned PyTorch/NumPy wheels."
        return @("python")
    }
    throw "Python 3.12 (or 3.11) was not found. Install Python 3.12 from python.org and re-run this script."
}

Write-Host "==> Checking Python installation..." -ForegroundColor Cyan
$pyLauncher = Resolve-Python
$venvDir = Join-Path $RepoRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "==> Creating virtual environment at .venv..." -ForegroundColor Cyan
    if ($pyLauncher.Count -eq 2) {
        & $pyLauncher[0] $pyLauncher[1] -m venv $venvDir
    } else {
        & $pyLauncher[0] -m venv $venvDir
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create .venv."
    }
} else {
    Write-Host "==> Using existing .venv at $venvDir" -ForegroundColor Green
}

Write-Host "==> Upgrading pip..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip."
}

Write-Host "==> Installing pinned requirements (including torch==2.7.1+cpu and numpy==1.26.4)..." -ForegroundColor Cyan
& $venvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install requirements.txt."
}

$checkpoint = Join-Path $RepoRoot "models\weights\AASIST-L.pth"
if ($FetchModel -or -not (Test-Path $checkpoint)) {
    if ($FetchModel) {
        Write-Host "==> Downloading and verifying AASIST-L checkpoint..." -ForegroundColor Cyan
        & $venvPython (Join-Path $RepoRoot "scripts\fetch_model.py")
        if ($LASTEXITCODE -ne 0) {
            throw "Model download/verification failed."
        }
    } else {
        Write-Host ""
        Write-Warning "AASIST-L checkpoint not found at models\weights\AASIST-L.pth."
        Write-Host "    Run: .\.venv\Scripts\python.exe scripts\fetch_model.py"
    }
} else {
    Write-Host "==> AASIST-L checkpoint already present at models\weights\AASIST-L.pth" -ForegroundColor Green
}

if ($AcquireDemo) {
    Write-Host "==> Acquiring local ASVspoof 2019 LA demo subset..." -ForegroundColor Cyan
    & $venvPython (Join-Path $RepoRoot "scripts\acquire_demo.py") --per-class 8
    if ($LASTEXITCODE -ne 0) {
        throw "Demo audio acquisition failed."
    }
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host ""
Write-Host "Model & demo-audio notes (see LICENSES.md):" -ForegroundColor Yellow
Write-Host "  - Benchmark audio is not bundled in the source archive."
Write-Host "  - To download the 16-clip ASVspoof 2019 LA demo subset locally, run:"
Write-Host "      .\.venv\Scripts\python.exe scripts\acquire_demo.py --per-class 8"
Write-Host "  - Optional (requires FFmpeg on PATH) to create noisy/MP3 derived clips:"
Write-Host "      .\.venv\Scripts\python.exe scripts\create_derived_examples.py"
Write-Host "  - To fetch/verify the pinned AASIST-L checkpoint if missing:"
Write-Host "      .\.venv\Scripts\python.exe scripts\fetch_model.py"
Write-Host ""
Write-Host "To start the API and Streamlit dashboard:" -ForegroundColor Cyan
Write-Host "  .\start_windows.bat"
