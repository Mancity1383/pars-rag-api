param(
    [switch]$SkipTesseract,
    [switch]$SkipPoppler
)

$ErrorActionPreference = "Stop"
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    throw "winget is required. Install Microsoft App Installer, then rerun this command."
}

if (-not $SkipTesseract) {
    winget install --id UB-Mannheim.TesseractOCR --exact `
        --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { throw "Tesseract installation failed." }
}

if (-not $SkipPoppler) {
    winget install --id oschwartz10612.Poppler --exact `
        --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { throw "Poppler installation failed." }
}

Write-Host "System tools installed. Open a new terminal, then run:"
Write-Host "  .\scripts\run.ps1 -Mode check"
Write-Host "For Persian OCR, confirm that 'fas' appears in: tesseract --list-langs"
