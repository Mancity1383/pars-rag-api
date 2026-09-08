param(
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
& $Python -m pip install "paddlepaddle==3.3.0" `
    "paddleocr==3.7.0" "paddlex==3.7.2" "pymupdf>=1.28,<2"
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR CPU installation failed." }

& $Python -c "import paddle, paddleocr, paddlex; print('PaddlePaddle:', paddle.__version__); print('PaddleOCR:', paddleocr.__version__); print('PaddleX:', paddlex.__version__)"
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR import verification failed." }

Write-Host "PaddleOCR CPU environment is ready at $VenvPath"
Write-Host "Set PADDLEOCR_LOCAL_ENABLED=true in .env when you want to enable it."
