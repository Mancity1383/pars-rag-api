param(
    [ValidateSet("cu118", "cu126", "cu129", "cu130")]
    [string]$Cuda = "cu126",
    [string]$VenvPath = "",
    [switch]$AdoptExistingEnvironment
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DefaultVenv = Join-Path (Split-Path -Parent $ProjectRoot) ".venv-paddleocr"
if (-not $VenvPath) { $VenvPath = $DefaultVenv }
$VenvPath = [System.IO.Path]::GetFullPath($VenvPath)
$DefaultVenv = [System.IO.Path]::GetFullPath($DefaultVenv)
$Python = Join-Path $VenvPath "Scripts\python.exe"
$Marker = Join-Path $VenvPath ".pars-rag-paddle-venv"
$Config = Join-Path $VenvPath "pyvenv.cfg"
$DriveRoot = [System.IO.Path]::GetPathRoot($VenvPath)
$Forbidden = @(
    [System.IO.Path]::GetPathRoot($VenvPath).TrimEnd('\'),
    [System.IO.Path]::GetFullPath($ProjectRoot).TrimEnd('\'),
    [System.IO.Path]::GetFullPath($env:USERPROFILE).TrimEnd('\')
)
if ($Forbidden -contains $VenvPath.TrimEnd('\')) {
    throw "Unsafe virtual-environment path refused: $VenvPath"
}

$NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $NvidiaSmi) {
    throw "nvidia-smi was not found. Install/repair the NVIDIA driver before changing Python packages."
}
$GpuLine = & $NvidiaSmi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | Select-Object -First 1
if ($LASTEXITCODE -ne 0 -or -not $GpuLine) {
    throw "nvidia-smi could not query the GPU. Nothing was changed."
}
$GpuParts = @($GpuLine -split ',' | ForEach-Object { $_.Trim() })
if ($GpuParts.Count -lt 3) { throw "Unexpected nvidia-smi output: $GpuLine" }
$MinimumDrivers = @{
    cu118 = [version]"522.06"
    cu126 = [version]"560.76"
    cu129 = [version]"576.02"
    cu130 = [version]"580.65"
}
$DriverVersion = [version]$GpuParts[2]
if ($DriverVersion -lt $MinimumDrivers[$Cuda]) {
    throw "NVIDIA driver $DriverVersion is too old for $Cuda; need $($MinimumDrivers[$Cuda]) or newer. Nothing was changed."
}

$FreeBytes = ([System.IO.DriveInfo]::new($DriveRoot)).AvailableFreeSpace
if ($FreeBytes -lt 10GB) {
    throw "At least 10 GB free space is required on $DriveRoot. Nothing was changed."
}

if (Test-Path -LiteralPath $Python) {
    if (-not (Test-Path -LiteralPath $Config)) {
        throw "The target has python.exe but is not a Python venv: $VenvPath"
    }
    if (-not (Test-Path -LiteralPath $Marker)) {
        if ($VenvPath -ne $DefaultVenv -and -not $AdoptExistingEnvironment) {
            throw "Refusing to modify an unowned venv. Use an empty path or pass -AdoptExistingEnvironment explicitly."
        }
        Set-Content -LiteralPath $Marker -Value "Managed by Pars RAG Paddle setup." -Encoding UTF8
    }
}
else {
    if ((Test-Path -LiteralPath $VenvPath) -and
        (Get-ChildItem -LiteralPath $VenvPath -Force -ErrorAction SilentlyContinue | Select-Object -First 1)) {
        throw "Refusing to write into a non-empty directory that is not a venv: $VenvPath"
    }
    py -3.12 -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { throw "Could not create the PaddleOCR environment." }
    Set-Content -LiteralPath $Marker -Value "Managed by Pars RAG Paddle setup." -Encoding UTF8
}

$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
& $Python -m pip install --upgrade "pip==25.2" "setuptools==80.9.0" "wheel==0.45.1"
if ($LASTEXITCODE -ne 0) { throw "Could not prepare pip." }
& $Python -m pip uninstall -y paddlepaddle paddlepaddle-gpu
if ($LASTEXITCODE -ne 0) { throw "Could not remove the previous Paddle runtime from the managed venv." }
$PaddleIndex = "https://www.paddlepaddle.org.cn/packages/stable/$Cuda/"
& $Python -m pip install "paddlepaddle-gpu==3.3.0" --index-url $PaddleIndex
if ($LASTEXITCODE -ne 0) { throw "PaddlePaddle GPU installation failed." }
& $Python -m pip install "paddleocr==3.7.0" `
    "paddlex==3.7.2" "pymupdf>=1.28,<2"
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR installation failed." }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR dependency verification failed." }

& $Python -c @"
import paddle
import paddleocr
import paddlex
if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
    raise SystemExit("Paddle GPU runtime is unavailable")
paddle.set_device("gpu:0")
result = paddle.matmul(paddle.ones([256, 256]), paddle.ones([256, 256])).numpy()
assert result.shape == (256, 256) and float(result[0, 0]) == 256.0
print(f"PaddlePaddle: {paddle.__version__}")
print(f"PaddleOCR: {paddleocr.__version__}")
print(f"PaddleX: {paddlex.__version__}")
print(f"CUDA build: {paddle.is_compiled_with_cuda()}")
print(f"Visible GPUs: {paddle.device.cuda.device_count()}")
print("GPU tensor test: OK")
"@
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR GPU verification failed." }

Write-Host "GPU preflight: $GpuLine"
Write-Host "PaddleOCR GPU environment is ready at $VenvPath"
