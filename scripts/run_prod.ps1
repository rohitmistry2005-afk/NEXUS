# Start NEXUS in local Windows production profile on localhost
param(
    [switch]$RebuildFrontend,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
        throw "Virtual environment not found at .\.venv\Scripts\python.exe"
    }

    $distIndex = Join-Path $ProjectRoot "frontend\dist\index.html"
    if ($RebuildFrontend -or -not (Test-Path $distIndex)) {
        Write-Host "Building frontend production bundle..."
        Push-Location (Join-Path $ProjectRoot "frontend")
        try {
            & npm run typecheck
            if ($LASTEXITCODE -ne 0) { throw "Frontend typecheck failed." }
            & npm run build
            if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed." }
        }
        finally {
            Pop-Location
        }
    }

    Write-Host "Verifying environment and storage headroom..."
    & .\.venv\Scripts\python.exe scripts\check_environment.py
    if ($LASTEXITCODE -ne 0) { throw "Environment audit failed." }

    Write-Host "Applying Alembic migrations (head)..."
    & .\.venv\Scripts\python.exe -m alembic upgrade head
    if ($LASTEXITCODE -ne 0) { throw "Alembic migration failed." }

    Write-Host "Launching NEXUS FastAPI server at http://$BindHost`:$Port ..."
    & .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host $BindHost --port $Port --workers 1
}
finally {
    Pop-Location
}
