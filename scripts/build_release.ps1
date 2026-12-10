# Build Machine Learning Studio standalone EXE + Windows Installer (.exe)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    & .\venv\Scripts\python.exe scripts\make_app_icon.py
    if ($LASTEXITCODE -ne 0) { throw "Icon generation failed." }

    & .\venv\Scripts\pyinstaller.exe packaging\ml_studio.spec --noconfirm --clean
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

    $Iscc = @(
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $Iscc) { throw "Inno Setup 6 (ISCC.exe) not found." }

    & $Iscc packaging\ml_studio.iss
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }

    Write-Host "Build complete:"
    Write-Host "  EXE folder : $Root\dist\MLStudio-2.0.0\MLStudio.exe"
    Write-Host "  Installer  : $Root\dist\MLStudio-Setup-2.0.0.exe"
} finally {
    Pop-Location
}
