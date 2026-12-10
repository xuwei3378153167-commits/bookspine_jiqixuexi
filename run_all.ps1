$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
foreach ($script in @('train_YOLO.py','run_YOLO.py')) {
    & .\.venv\Scripts\python.exe $script
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& .\.venv-ocr\Scripts\python.exe .\run_Paddle.py
exit $LASTEXITCODE
