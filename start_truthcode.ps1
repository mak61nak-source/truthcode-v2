$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir "backend"
$EnvFile = Join-Path $BackendDir ".env"
$EnvExample = Join-Path $BackendDir ".env.example"

if (-not (Test-Path $EnvFile) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvFile
}

# Prompt once and save GEMINI_API_KEY into v2\backend\.env if empty
if (Test-Path $EnvFile) {
    $envLines = Get-Content $EnvFile
    $keyLine = $envLines | Where-Object { $_ -match '^\s*GEMINI_API_KEY\s*=' } | Select-Object -First 1
    $currentKey = if ($keyLine) { ($keyLine -split '=', 2)[1].Trim() } else { "" }

    if ([string]::IsNullOrWhiteSpace($currentKey)) {
        Write-Host ""
        Write-Host "GEMINI_API_KEY is empty in v2\backend\.env." -ForegroundColor Yellow
        $entered = (Read-Host "Paste your Gemini API key (or press Enter to skip)").Trim()
        if (-not [string]::IsNullOrWhiteSpace($entered)) {
            if ($keyLine) {
                $envLines = $envLines | ForEach-Object {
                    if ($_ -match '^\s*GEMINI_API_KEY\s*=') { "GEMINI_API_KEY=$entered" } else { $_ }
                }
            } else {
                $envLines += "GEMINI_API_KEY=$entered"
            }
            [System.IO.File]::WriteAllLines($EnvFile, $envLines, [System.Text.UTF8Encoding]::new($false))
            Write-Host "Saved GEMINI_API_KEY to v2\backend\.env." -ForegroundColor Green
        }
    }
}

$Port = 8000
$Url = "http://127.0.0.1:$Port"

# Stop any stale backend process already bound to port 8000 so updated code always loads cleanly
try {
    $existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($existing) {
        $existing | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object {
            if ($_ -gt 0 -and $_ -ne $PID) {
                Write-Host "Stopping previous TruthCode server on port $Port (PID $_)..." -ForegroundColor Yellow
                Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue
            }
        }
        Start-Sleep -Milliseconds 800
    }
} catch {
    # Ignore if Get-NetTCPConnection is unavailable
}

Write-Host "Starting TruthCode v2 server on $Url ..." -ForegroundColor Cyan

# Launch browser cleanly in background once health check succeeds
Start-Job -ScriptBlock {
    param($CheckUrl)
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 750
        try {
            $res = Invoke-WebRequest -Uri "$CheckUrl/api/v1/health" -UseBasicParsing -TimeoutSec 2
            if ($res.StatusCode -eq 200) {
                Start-Process $CheckUrl
                break
            }
        } catch {
            # Waiting for uvicorn startup
        }
    }
} -ArgumentList $Url | Out-Null

Set-Location $BackendDir
python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
