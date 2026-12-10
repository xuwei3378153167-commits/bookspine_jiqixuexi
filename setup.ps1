param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Step($Exe, [string[]]$Arguments) {
    if ($DryRun) {
        Write-Host "$Exe $($Arguments -join ' ')"
        return
    }
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe exited with code $LASTEXITCODE." }
}

& py -3.13 -c "import platform, sys; assert platform.machine().lower() in ('amd64', 'x86_64') and sys.maxsize > 2**32"
if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.13 for Windows first.' }

$yolo = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$ocr = Join-Path $PSScriptRoot '.venv-ocr\Scripts\python.exe'
$wheel = 'https://paddle-whl.bj.bcebos.com/stable/cu130/paddlepaddle-gpu/paddlepaddle_gpu-3.3.1-cp313-cp313-win_amd64.whl'
if (!(Test-Path -LiteralPath $yolo)) { Invoke-Step py @('-3.13','-m','venv','.venv') }
if (!(Test-Path -LiteralPath $ocr)) { Invoke-Step py @('-3.13','-m','venv','.venv-ocr') }
Invoke-Step $yolo @('-m','pip','install','torch==2.11.0+cu128','torchvision==0.26.0+cu128','--index-url','https://download.pytorch.org/whl/cu128')
Invoke-Step $yolo @('-m','pip','install','-r','requirements-yolo.txt','--index-url','https://pypi.org/simple')
Invoke-Step $ocr @('-m','pip','install',$wheel,'-r','requirements-ocr.txt','--index-url','https://pypi.org/simple')
Invoke-Step $yolo @('-m','pip','check')
Invoke-Step $ocr @('-m','pip','check')
Invoke-Step $yolo @('-c','import torch, ultralytics; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))')
$nvidia = Join-Path $PSScriptRoot '.venv-ocr\Lib\site-packages\nvidia'
$env:Path = "$(Join-Path $nvidia 'cu13\bin\x86_64');$(Join-Path $nvidia 'cudnn\bin');$env:Path"
Invoke-Step $ocr @('-c','import paddle, paddleocr; paddle.set_device(''gpu:0''); assert paddle.ones([2]).numpy().tolist() == [1.0, 1.0]; print(''Paddle GPU ready.'')')
