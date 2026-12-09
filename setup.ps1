param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

$venv = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venv "Scripts\python.exe"
$requirements = Join-Path $PSScriptRoot "requirements.txt"
$checkPython = "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 12), (3, 13)) else 'Python 3.12 or 3.13 is required.')"

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    & $Python -c $checkPython
    if ($LASTEXITCODE -ne 0) {
        throw "Select a supported Python interpreter with -Python."
    }
    & $Python -m venv $venv
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the virtual environment at $venv."
    }
}

& $venvPython -c $checkPython
if ($LASTEXITCODE -ne 0) {
    throw "The existing .venv requires Python 3.12 or 3.13."
}

& $venvPython -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed. Run setup.ps1 again after resolving the error."
}

& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) {
    throw "Installed dependencies have conflicts."
}

Write-Host "Environment ready. Python: $venvPython"
