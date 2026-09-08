param(
    [ValidateSet("standard", "full", "dev")]
    [string]$Profile = "standard",
    [ValidateSet("none", "embedding", "required", "all")]
    [string]$Models = "required",
    [switch]$SkipDependencies,
    [switch]$SkipCheck
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    $Arguments = @("-3.12", "scripts/bootstrap.py", "--profile", $Profile, "--models", $Models)
    if ($SkipDependencies) { $Arguments += "--skip-dependencies" }
    if ($SkipCheck) { $Arguments += "--skip-check" }
    & py @Arguments
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}
