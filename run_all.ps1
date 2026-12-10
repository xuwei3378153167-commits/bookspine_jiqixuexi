$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

foreach ($script in @('train_YOLO.py', 'run_YOLO.py', 'run_Paddle.py')) {
    Write-Host "`n===== $script =====" -ForegroundColor Cyan
    if ($script -eq 'run_Paddle.py') {
        $env:Path = "$(Join-Path $PSScriptRoot '.venv-ocr\Lib\site-packages\nvidia\cu13\bin\x86_64');$(Join-Path $PSScriptRoot '.venv-ocr\Lib\site-packages\nvidia\cudnn\bin');$env:Path"
    }
    if ($script -eq 'run_Paddle.py') {
        $python = Join-Path $PSScriptRoot '.venv-ocr\Scripts\python.exe'
    }
    & $python (Join-Path $PSScriptRoot $script)
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nStopped: $script (exit code $LASTEXITCODE)" -ForegroundColor Red
        Read-Host 'Press Enter to close'
        exit $LASTEXITCODE
    }
}
Write-Host '`nAll scripts completed.' -ForegroundColor Green
Read-Host 'Press Enter to close'