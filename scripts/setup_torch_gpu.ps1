param()

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPath = Join-Path $ProjectRoot ".venv"
$Python = Join-Path $VenvPath "Scripts\python.exe"
$Config = Join-Path $VenvPath "pyvenv.cfg"
$Marker = Join-Path $VenvPath ".pars-rag-main-venv"
if (-not (Test-Path -LiteralPath $Python) -or -not (Test-Path -LiteralPath $Config)) {
    throw "Missing managed API venv. Run scripts/bootstrap.py before this script."
}
if (-not (Test-Path -LiteralPath $Marker)) {
    throw "Refusing to modify an unowned API venv. Run scripts/bootstrap.py to create the managed .venv."
}

$NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $NvidiaSmi) {
    throw "nvidia-smi was not found. Install/repair the NVIDIA driver first. Nothing was changed."
}
$GpuLine = & $NvidiaSmi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | Select-Object -First 1
if ($LASTEXITCODE -ne 0 -or -not $GpuLine) {
    throw "nvidia-smi could not query the GPU. Nothing was changed."
}
if ($GpuLine -notmatch '^(.*),\s*([0-9]+)\s+MiB,\s*([0-9.]+)') {
    throw "Unexpected nvidia-smi output: $GpuLine"
}
$GpuName = $Matches[1].Trim()
$GpuMemoryMiB = [int]$Matches[2]
$DriverVersion = [version]$Matches[3]
if ($GpuMemoryMiB -lt 7500) {
    throw "The RTX profile requires at least 7500 MiB visible VRAM; found $GpuMemoryMiB MiB. Nothing was changed."
}
if ($DriverVersion -lt [version]"560.76") {
    throw "NVIDIA driver $DriverVersion is too old for CUDA 12.6; need 560.76 or newer. Nothing was changed."
}

$FreeBytes = ([System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($VenvPath))).AvailableFreeSpace
if ($FreeBytes -lt 8GB) {
    throw "At least 8 GB free space is required for the CUDA wheel. Nothing was changed."
}

$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
# Poetry has already installed the PyPI build with the same public version.
# Force replacement so pip cannot incorrectly report that the CUDA wheel is
# already satisfied. Dependencies were resolved and checked by bootstrap.
& $Python -m pip install --force-reinstall --no-deps `
    "torch==2.13.0" "torchvision==0.28.0" `
    --index-url "https://download.pytorch.org/whl/cu126"
if ($LASTEXITCODE -ne 0) { throw "PyTorch/torchvision CUDA 12.6 installation failed." }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw "PyTorch/torchvision dependency verification failed." }

& $Python -c @"
import torch
import torchvision
from torchvision.ops import nms

if torch.__version__.split("+", 1)[0] != "2.13.0":
    raise SystemExit(f"Expected PyTorch 2.13.0, got {torch.__version__!r}")
if torchvision.__version__.split("+", 1)[0] != "0.28.0":
    raise SystemExit(f"Expected torchvision 0.28.0, got {torchvision.__version__!r}")
if torch.version.cuda != "12.6":
    raise SystemExit(f"Expected CUDA 12.6 wheel, got {torch.version.cuda!r}")
if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is false")
x = torch.ones((512, 512), device="cuda")
y = x @ x
boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=torch.float32, device="cuda")
scores = torch.tensor([0.9, 0.8], device="cuda")
kept = nms(boxes, scores, 0.5)
torch.cuda.synchronize()
assert y.shape == (512, 512) and float(y[0, 0].cpu()) == 512.0
assert kept.tolist() == [0]
print(f"PyTorch: {torch.__version__}")
print(f"torchvision: {torchvision.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Visible VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**2:.0f} MiB")
print("GPU tensor and torchvision operator tests: OK")
"@
if ($LASTEXITCODE -ne 0) { throw "PyTorch/torchvision GPU verification failed." }

Write-Host "GPU preflight: $GpuName, $GpuMemoryMiB MiB, driver $DriverVersion"
Write-Host "PyTorch/torchvision CUDA 12.6 is ready in $VenvPath"
