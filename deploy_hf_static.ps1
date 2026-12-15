$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FrontendDir = Join-Path $RootDir "frontend"
$DistDir = Join-Path $FrontendDir "dist"

Write-Host "Optional: Paste your live Render backend URL (e.g. https://truthcode-v2-api.onrender.com)" -ForegroundColor Cyan
$backendUrl = (Read-Host "Backend URL (or press Enter to keep static browser fallback)").Trim().TrimEnd('/')

if (-not [string]::IsNullOrWhiteSpace($backendUrl)) {
    Write-Host "Rebuilding frontend connected to $backendUrl ..." -ForegroundColor Cyan
    $env:VITE_API_BASE_URL = $backendUrl
    Push-Location $FrontendDir
    try {
        npm run build
    } finally {
        Pop-Location
        Remove-Item Env:VITE_API_BASE_URL -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path $DistDir)) {
    throw "Build output not found at $DistDir. Run 'npm run build' in v2\frontend first."
}

Write-Host "Deploying v2\frontend\dist to Hugging Face Space (maazcreates09/truthcode-forensics)..." -ForegroundColor Cyan
$token = (Read-Host "Paste your Hugging Face Write token (hf_...)").Trim()
if ([string]::IsNullOrWhiteSpace($token)) {
    throw "Hugging Face Write token is required to deploy."
}

$env:HF_TOKEN = $token
try {
    python -c "import os; from huggingface_hub import HfApi; HfApi(token=os.environ['HF_TOKEN']).upload_folder(folder_path=r'$DistDir', repo_id='maazcreates09/truthcode-forensics', repo_type='space', delete_patterns=['*'])"
    Write-Host ""
    Write-Host "Deployed successfully!" -ForegroundColor Green
    Write-Host "Space Page:  https://huggingface.co/spaces/maazcreates09/truthcode-forensics"
    Write-Host "Direct App:  https://maazcreates09-truthcode-forensics.static.hf.space/index.html"
} finally {
    Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue
}
