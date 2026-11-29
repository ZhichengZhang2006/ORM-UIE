$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
& 'D:/Anaconda/envs/mmcv/python.exe' -u 'tools/run_fidelity_v3.py' *>&1 |
  Tee-Object -FilePath 'reports/fidelity_v3/queue.log' -Append
if ($LASTEXITCODE -ne 0) { throw "V3 experiment exited with code $LASTEXITCODE" }

