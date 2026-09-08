param(
    [ValidateSet("cu118", "cu126", "cu129", "cu130")]
    [string]$Cuda = "cu126",
    [string]$VenvPath = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $VenvPath) {
    $VenvPath = Join-Path (Split-Path -Parent $ProjectRoot) ".venv-paddleocr"
}
$Python = Join-Path $VenvPath "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    py -3.12 -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { throw "Could not create the PaddleOCR environment." }
}

& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Could not update pip." }
& $Python -m pip uninstall -y paddlepaddle paddlepaddle-gpu
if ($LASTEXITCODE -ne 0) { throw "Could not remove the previous Paddle runtime." }
$PaddleIndex = "https://www.paddlepaddle.org.cn/packages/stable/$Cuda/"
& $Python -m pip install "paddlepaddle-gpu==3.3.0" -i $PaddleIndex
if ($LASTEXITCODE -ne 0) { throw "PaddlePaddle GPU installation failed." }
& $Python -m pip install "paddleocr==3.7.0" `
    "paddlex==3.7.2" "pymupdf>=1.28,<2"
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR installation failed." }

& $Python -c @"
import paddle
import paddleocr
import paddlex
print(f"PaddlePaddle: {paddle.__version__}")
print(f"PaddleOCR: {paddleocr.__version__}")
print(f"PaddleX: {paddlex.__version__}")
print(f"CUDA build: {paddle.is_compiled_with_cuda()}")
print(f"Visible GPUs: {paddle.device.cuda.device_count()}")
if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
    raise SystemExit("GPU runtime is not available; verify the NVIDIA driver and CUDA wheel.")
"@
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR GPU verification failed." }

Write-Host "PaddleOCR GPU environment is ready at $VenvPath"
