<#
.SYNOPSIS
    24/7 Watchdog Launcher for QUANT AI (Windows PC or Windows VPS)
.DESCRIPTION
    1. Starts MetaTrader 5 desktop terminal if installed and not already running.
    2. Applies any pending Alembic database migrations.
    3. Runs QUANT AI (--run-24x7) in an auto-restart watchdog loop so transient crashes recover automatically.
#>

$ErrorActionPreference = "Continue"
$RootDir = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"
$AlembicExe = Join-Path $RootDir ".venv\Scripts\alembic.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment python not found at $PythonExe"
    exit 1
}

$PossibleTerminals = @(
    $env:MT5_TERMINAL_PATH,
    "C:\Program Files\XM Global MT5\terminal64.exe",
    "C:\Program Files\MetaTrader 5\terminal64.exe"
) | Where-Object { $_ -and (Test-Path $_) }

if ($PossibleTerminals.Count -gt 0) {
    $TermExe = $PossibleTerminals[0]
    $Running = Get-Process -Name "terminal64" -ErrorAction SilentlyContinue
    if (-not $Running) {
        Write-Host "[QUANT AI] Launching MT5 Terminal: $TermExe"
        Start-Process -FilePath $TermExe
        Start-Sleep -Seconds 5
    }
} else {
    Write-Warning "[QUANT AI] No MT5 terminal64.exe found. Ensure MetaTrader 5 Desktop is installed and logged into your Demo account."
}

Set-Location $RootDir
if (Test-Path $AlembicExe) {
    Write-Host "[QUANT AI] Ensuring database schema is up to date..."
    & $AlembicExe upgrade head
}

Write-Host "[QUANT AI] Starting 24/7 API + MT5 Auto-Reconnect + Demo Loop watchdog..."
while ($true) {
    $ts = (Get-Date).ToString("s")
    Write-Host "[$ts] Launching quant_ai.main --run-24x7 ..."
    & $PythonExe -m quant_ai.main --run-24x7 --interval-seconds 60
    $code = $LASTEXITCODE
    Write-Warning "[$((Get-Date).ToString('s'))] Process exited with code $code. Restarting in 5 seconds..."
    Start-Sleep -Seconds 5
}

