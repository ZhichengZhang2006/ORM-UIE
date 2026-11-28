$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:TORCH_HOME = Join-Path $PSScriptRoot 'cache/torch'
$env:HF_HOME = Join-Path $PSScriptRoot 'cache/huggingface'
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot 'cache/ultralytics'
$env:YOLO_AUTOINSTALL = 'false'
$env:WANDB_MODE = 'disabled'
$env:COMET_MODE = 'DISABLED'
& 'D:/Anaconda/envs/mmcv/python.exe' -u tools/run_followup.py
exit $LASTEXITCODE

