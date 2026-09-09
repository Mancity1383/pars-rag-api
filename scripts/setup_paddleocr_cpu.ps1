param(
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

$FreeBytes = ([System.IO.DriveInfo]::new($DriveRoot)).AvailableFreeSpace
if ($FreeBytes -lt 8GB) {
    throw "At least 8 GB free space is required on $DriveRoot. Nothing was changed."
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
& $Python -m pip install "paddlepaddle==3.3.0" `
    "paddleocr==3.7.0" "paddlex==3.7.2" "pymupdf>=1.28,<2"
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR CPU installation failed." }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR dependency verification failed." }

& $Python -c @"
import paddle
import paddleocr
import paddlex
paddle.set_device("cpu")
result = paddle.matmul(paddle.ones([8, 8]), paddle.ones([8, 8])).numpy()
assert result.shape == (8, 8) and float(result[0, 0]) == 8.0
print(f"PaddlePaddle: {paddle.__version__}")
print(f"PaddleOCR: {paddleocr.__version__}")
print(f"PaddleX: {paddlex.__version__}")
print("CPU tensor test: OK")
"@
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR CPU runtime verification failed." }

Write-Host "PaddleOCR CPU environment is ready at $VenvPath"
Write-Host "Set PADDLEOCR_LOCAL_ENABLED=true in .env when you want text OCR enabled."
