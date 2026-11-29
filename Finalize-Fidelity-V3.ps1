$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:TORCH_HOME = Join-Path $PSScriptRoot 'cache/torch'
$env:HF_HOME = Join-Path $PSScriptRoot 'cache/huggingface'
& 'D:/Anaconda/envs/mmcv/python.exe' -u 'tools/finalize_fidelity_v3.py' *>&1 |
  Tee-Object -FilePath 'reports/fidelity_v3/final_queue.log' -Append
if ($LASTEXITCODE -ne 0) { throw "V3 finalization exited with code $LASTEXITCODE" }

