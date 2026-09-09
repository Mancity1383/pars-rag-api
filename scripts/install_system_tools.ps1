[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$SkipTesseract,
    [switch]$SkipPoppler
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
if ($env:OS -ne "Windows_NT") {
    throw "This installer supports Windows only. No changes were made."
}
$Winget = Get-Command winget -ErrorAction SilentlyContinue
if (-not $Winget) {
    throw "winget is required. Install Microsoft App Installer, then rerun this command."
}

function Test-WingetPackage {
    param([Parameter(Mandatory = $true)][string]$Id)
    & $Winget.Source list --id $Id --exact --source winget --disable-interactivity *> $null
    return $LASTEXITCODE -eq 0
}

function Install-WingetPackage {
    param(
        [Parameter(Mandatory = $true)][string]$Id,
        [Parameter(Mandatory = $true)][string]$Label
    )
    if (Test-WingetPackage -Id $Id) {
        Write-Host "$Label is already installed; leaving it unchanged."
        return
    }
    if (-not $PSCmdlet.ShouldProcess($Id, "Install $Label from the winget community source")) {
        return
    }
    & $Winget.Source install --id $Id --exact --source winget `
        --accept-package-agreements --accept-source-agreements `
        --disable-interactivity
    if ($LASTEXITCODE -ne 0) { throw "$Label installation failed." }
    if (-not (Test-WingetPackage -Id $Id)) {
        throw "$Label was not visible in winget after installation."
    }
}

if (-not $SkipTesseract) {
    Install-WingetPackage -Id "UB-Mannheim.TesseractOCR" -Label "Tesseract OCR"
}
if (-not $SkipPoppler) {
    Install-WingetPackage -Id "oschwartz10612.Poppler" -Label "Poppler"
}

Write-Host "System-tool installation finished. Existing packages were not upgraded or removed."
Write-Host "Open a new PowerShell and run:"
Write-Host "  tesseract --version"
Write-Host "  tesseract --list-langs"
Write-Host "  pdftoppm -v"
Write-Host "Persian OCR additionally requires the 'fas' language in tesseract --list-langs."
