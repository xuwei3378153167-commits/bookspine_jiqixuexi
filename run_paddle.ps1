$originalPath = $env:Path
try {
    $env:Path = "$(Join-Path $PSScriptRoot '.venv\Lib\site-packages\nvidia\cu13\bin\x86_64');$(Join-Path $PSScriptRoot '.venv\Lib\site-packages\nvidia\cudnn\bin');$env:Path"
    & (Join-Path $PSScriptRoot '.venv\Scripts\python.exe') (Join-Path $PSScriptRoot 'run_Paddle.py')
} finally {
    $env:Path = $originalPath
}
Read-Host "运行结束，按回车键关闭窗口"
