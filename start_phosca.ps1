param(
    [switch]$NoBrowser,
    [switch]$Web
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path $PSScriptRoot).Path
Set-Location $root

if (!$Web -and !$NoBrowser) {
    $current = Join-Path $root "desktop/build/current-executable.txt"
    $desktop = Join-Path $root "desktop/build/enterprise/PhoSca.exe"
    if (Test-Path -LiteralPath $current) {
        $desktop = Get-Content -LiteralPath $current -TotalCount 1
    }
    if (!(Test-Path -LiteralPath $desktop)) {
        & (Join-Path $root "build_desktop.ps1")
        $desktop = Get-Content -LiteralPath $current -TotalCount 1
    }
    Start-Process -FilePath $desktop
    return
}

Write-Host "Starting PhoSca..." -ForegroundColor Cyan

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker was not found. Start Docker Desktop and try again."
}

try {
    docker info *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Desktop is not running. Start it and try again."
    }
} catch {
    throw $_
}

if (-not (Test-Path (Join-Path $root ".env"))) {
    throw "The project .env file is missing. Copy .env.example to .env and configure it first."
}

& (Join-Path $root "scripts/set_build_version.ps1")
docker compose up --build -d
if ($LASTEXITCODE -ne 0) {
    throw "PhoSca could not be started. Check the Docker output above."
}

Write-Host "PhoSca is running." -ForegroundColor Green
Write-Host "Web UI: http://localhost/" -ForegroundColor Green
Write-Host "Backend API: http://localhost:8000/" -ForegroundColor Green

if (-not $NoBrowser) {
    Start-Process "http://localhost/"
}

Write-Host "This window can be closed; the Docker services will keep running." -ForegroundColor DarkGray
