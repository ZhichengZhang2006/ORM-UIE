$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_HOME = Join-Path $PSScriptRoot 'cache/torch'
$env:HF_HOME = Join-Path $PSScriptRoot 'cache/huggingface'
& 'D:/Anaconda/envs/mmcv/python.exe' -u tools/run_matched.py
exit $LASTEXITCODE

