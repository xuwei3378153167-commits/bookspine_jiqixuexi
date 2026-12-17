$originalPath = $env:Path
try {
    Set-Location -LiteralPath $PSScriptRoot
    $env:Path = "$(Join-Path $PSScriptRoot '.venv\Lib\site-packages\nvidia\cu13\bin\x86_64');$(Join-Path $PSScriptRoot '.venv\Lib\site-packages\nvidia\cudnn\bin');$env:Path"
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    & $python (Join-Path $PSScriptRoot 'run_Paddle.py')
    if ($LASTEXITCODE -eq 0) {
        Write-Host "`n开始比较标注数据集，表格将保存到 OCR_output\ocr_comparison.csv"
        & $python (Join-Path $PSScriptRoot 'compare_OCR.py')
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "运行失败，退出代码：$LASTEXITCODE" -ForegroundColor Red
    }
} finally {
    $env:Path = $originalPath
}
Read-Host '运行结束，按回车键关闭窗口'
