$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

foreach ($script in @('train_YOLO.py', 'run_YOLO.py', 'run_Paddle.py')) {
    Write-Host "`n===== $script =====" -ForegroundColor Cyan
    $originalPath = $env:Path
    try {
        if ($script -eq 'run_Paddle.py') {
            $env:Path = "$(Join-Path $PSScriptRoot '.venv\Lib\site-packages\nvidia\cu13\bin\x86_64');$(Join-Path $PSScriptRoot '.venv\Lib\site-packages\nvidia\cudnn\bin');$env:Path"
        }
        & $python (Join-Path $PSScriptRoot $script)
    } finally {
        $env:Path = $originalPath
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nStopped: $script (exit code $LASTEXITCODE)" -ForegroundColor Red
        Read-Host 'Press Enter to close'
        exit $LASTEXITCODE
    }
}
Write-Host '`nAll scripts completed.' -ForegroundColor Green
Read-Host 'Press Enter to close'