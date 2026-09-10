[CmdletBinding()]
param(
    [ValidateSet("cpu", "rtx4060")]
    [string]$Hardware = "cpu",
    [string]$WebPath = "",
    [switch]$SkipWeb,
    [switch]$InstallSystemTools,
    [switch]$PreflightOnly
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
if ($env:OS -ne "Windows_NT") {
    throw "This full installer supports Windows only. No changes were made."
}
$WindowsBuildText = (Get-ItemProperty `
    -LiteralPath "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion" `
    -Name CurrentBuildNumber).CurrentBuildNumber
$WindowsBuild = 0
if (-not [int]::TryParse($WindowsBuildText, [ref]$WindowsBuild) -or $WindowsBuild -lt 19045) {
    throw "Windows 10 22H2 (build 19045) or Windows 11 is required. Found build $WindowsBuildText. No changes were made."
}

$ProjectRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot "pyproject.toml")) -or
    -not (Test-Path -LiteralPath (Join-Path $ProjectRoot "poetry.lock"))) {
    throw "Run this script from a complete Pars RAG API checkout."
}

if (-not $SkipWeb) {
    if (-not $WebPath) {
        $Parent = Split-Path -Parent $ProjectRoot
        $Candidates = @(
            (Join-Path $Parent "pars-rag-web"),
            (Join-Path $Parent "six-figure-rag-web")
        )
        $WebPath = $Candidates | Where-Object {
            Test-Path -LiteralPath (Join-Path $_ "package-lock.json")
        } | Select-Object -First 1
    }
    if (-not $WebPath) {
        throw "Frontend checkout was not found. Pass -WebPath or use -SkipWeb."
    }
    $WebPath = [System.IO.Path]::GetFullPath($WebPath)
    if (-not (Test-Path -LiteralPath (Join-Path $WebPath "package-lock.json"))) {
        throw "Frontend package-lock.json was not found at $WebPath"
    }
}

$PythonText = & py -3.12 --version 2>&1
if ($LASTEXITCODE -ne 0 -or $PythonText -notmatch '^Python 3\.12\.') {
    throw "Python 3.12 x64 with the py launcher is required. No changes were made."
}
$PythonArch = & py -3.12 -c "import platform; print(platform.architecture()[0])"
if ($LASTEXITCODE -ne 0 -or $PythonArch.Trim() -ne "64bit") {
    throw "64-bit Python 3.12 is required. No changes were made."
}

$GitCommand = Get-Command git -ErrorAction SilentlyContinue
if (-not $GitCommand) { throw "Git is required. No changes were made." }
$GitText = (& git --version) -replace '^git version ', ''
if ([version]($GitText -split '\.windows')[0] -lt [version]"2.40.0") {
    throw "Git 2.40 or newer is required; found $GitText. No changes were made."
}
if (-not $SkipWeb) {
    $NodeCommand = Get-Command node -ErrorAction SilentlyContinue
    $NpmCommand = Get-Command npm -ErrorAction SilentlyContinue
    if (-not $NodeCommand -or -not $NpmCommand) {
        throw "Node.js 24 LTS and npm 11 are required for the frontend. No changes were made."
    }
    $NodeVersion = [version]((& node --version).TrimStart('v'))
    $NpmVersion = [version]((& npm --version).Trim())
    if ($NodeVersion.Major -ne 24 -or $NodeVersion -lt [version]"24.20.0") {
        throw "Use Node.js 24.20.0 or newer in the 24.x LTS line; found $NodeVersion."
    }
    if ($NpmVersion -lt [version]"11.19.0") { throw "npm 11.19.0 or newer is required; found $NpmVersion." }
}

try {
    Add-Type -AssemblyName Microsoft.VisualBasic -ErrorAction Stop
    $RamBytes = [double]([Microsoft.VisualBasic.Devices.ComputerInfo]::new()).TotalPhysicalMemory
}
catch {
    $RamBytes = [double][System.GC]::GetGCMemoryInfo().TotalAvailableMemoryBytes
}
# A marketed 16 GB machine normally exposes a little under 16 GiB to Windows.
if ($RamBytes -lt 15GB) {
    throw "The complete profile requires at least 16 GB RAM. No changes were made."
}
$DriveRoot = [System.IO.Path]::GetPathRoot($ProjectRoot)
$FreeBytes = ([System.IO.DriveInfo]::new($DriveRoot)).AvailableFreeSpace
$RequiredDisk = 40GB
if ($Hardware -eq "rtx4060") { $RequiredDisk = 48GB }
if ($FreeBytes -lt $RequiredDisk) {
    throw "At least $([math]::Round($RequiredDisk / 1GB)) GB free space is required on $DriveRoot. No changes were made."
}

$GpuLine = $null
if ($Hardware -eq "rtx4060") {
    $NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $NvidiaSmi) {
        throw "nvidia-smi is missing. Install the NVIDIA driver first; CUDA Toolkit is not required."
    }
    $GpuLine = & $NvidiaSmi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | Select-Object -First 1
    if ($LASTEXITCODE -ne 0 -or $GpuLine -notmatch '^(.*),\s*([0-9]+)\s+MiB,\s*([0-9.]+)') {
        throw "Could not validate NVIDIA GPU, VRAM, and driver. No changes were made."
    }
    $GpuName = $Matches[1].Trim()
    $GpuMemoryMiB = [int]$Matches[2]
    $GpuDriver = [version]$Matches[3]
    if ($GpuMemoryMiB -lt 7500) {
        throw "The RTX profile requires at least 7500 MiB visible VRAM; found $GpuMemoryMiB MiB."
    }
    if ($GpuDriver -lt [version]"560.76") {
        throw "NVIDIA driver 560.76 or newer is required for CUDA 12.6; found $GpuDriver."
    }
}

Write-Host "Preflight passed"
Write-Host "  Windows:   build $WindowsBuild"
Write-Host "  API:       $ProjectRoot"
if (-not $SkipWeb) { Write-Host "  Web:       $WebPath" }
Write-Host "  Python:    $PythonText ($PythonArch)"
Write-Host "  Git:       $GitText"
if (-not $SkipWeb) { Write-Host "  Node/npm:  $NodeVersion / $NpmVersion" }
Write-Host "  RAM:       $([math]::Round($RamBytes / 1GB, 1)) GB"
Write-Host "  Disk free: $([math]::Round($FreeBytes / 1GB, 1)) GB"
if ($GpuLine) { Write-Host "  GPU:       $GpuName, $GpuMemoryMiB MiB, driver $GpuDriver" }
if ($PreflightOnly) {
    Write-Host "PreflightOnly was requested; no files or packages were changed."
    exit 0
}

Push-Location $ProjectRoot
try {
    if ($InstallSystemTools) {
        & (Join-Path $PSScriptRoot "install_system_tools.ps1")
        if ($LASTEXITCODE -ne 0) { throw "System-tool installation failed." }
    }

    & py -3.12 (Join-Path $PSScriptRoot "bootstrap.py") --profile dev --models all
    if ($LASTEXITCODE -ne 0) { throw "API bootstrap failed." }

    if ($Hardware -eq "rtx4060") {
        & (Join-Path $PSScriptRoot "setup_torch_gpu.ps1")
        if ($LASTEXITCODE -ne 0) { throw "PyTorch GPU setup failed." }
        & (Join-Path $PSScriptRoot "setup_paddleocr_gpu.ps1") -Cuda cu126
        if ($LASTEXITCODE -ne 0) { throw "PaddleOCR GPU setup failed." }
    }
    else {
        & (Join-Path $PSScriptRoot "setup_paddleocr_cpu.ps1")
        if ($LASTEXITCODE -ne 0) { throw "PaddleOCR CPU setup failed." }
    }

    & (Join-Path $ProjectRoot ".venv\Scripts\python.exe") scripts/check_setup.py
    if ($LASTEXITCODE -ne 0) { throw "Post-install API check failed." }
}
finally {
    Pop-Location
}

if (-not $SkipWeb) {
    Push-Location $WebPath
    try {
        if (-not (Test-Path -LiteralPath ".env.local")) {
            Copy-Item -LiteralPath ".env.sample" -Destination ".env.local"
            Write-Host "Created frontend .env.local; no existing file was overwritten."
        }
        else {
            Write-Host "Keeping the existing frontend .env.local unchanged."
        }
        & npm ci
        if ($LASTEXITCODE -ne 0) { throw "Frontend npm ci failed." }
        & npm run check
        if ($LASTEXITCODE -ne 0) { throw "Frontend lint/type-check failed." }
    }
    finally {
        Pop-Location
    }
}

Write-Host "Complete local toolchain is ready."
Write-Host "Next: edit API .env, install/configure Oracle, initialize the schema, then start API and Web."
