param(
    [ValidateSet("api", "worker", "redis", "docker", "check", "oracle")]
    [string]$Mode = "api",
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Reload,
    [switch]$StrictCheck
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
Push-Location $ProjectRoot
try {
    if ($Mode -eq "docker") {
        docker compose up --build
        exit $LASTEXITCODE
    }
    if ($Mode -eq "redis") {
        docker compose up -d redis
        exit $LASTEXITCODE
    }
    if (-not (Test-Path -LiteralPath $Python)) {
        throw "Missing .venv. Run: py -3.12 scripts/bootstrap.py"
    }
    if (-not (Test-Path -LiteralPath ".env")) {
        throw "Missing .env. Run the setup script first."
    }

    if ($Mode -eq "check") {
        $Arguments = @("scripts/check_setup.py", "--services")
        if ($StrictCheck) { $Arguments += "--strict" }
        & $Python @Arguments
        exit $LASTEXITCODE
    }
    if ($Mode -eq "oracle") {
        & $Python init_oracle_db.py
        exit $LASTEXITCODE
    }
    if ($Mode -eq "worker") {
        & $Python -m celery -A src.services.celery:celery_app worker --loglevel=info --pool=threads
        exit $LASTEXITCODE
    }

    $Arguments = @("-m", "uvicorn", "src.server:app", "--host", $BindHost, "--port", $Port)
    if ($Reload) { $Arguments += "--reload" }
    & $Python @Arguments
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
