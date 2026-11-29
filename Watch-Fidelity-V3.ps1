$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$Host.UI.RawUI.WindowTitle = 'ORM-UIE v3.0 | Training and Validation'
while ($true) {
  Clear-Host
  Write-Host ('ORM-UIE v3.0   ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
  Write-Host 'Current phase'
  foreach ($file in @('reports/fidelity_v3/status.json','reports/fidelity_v3/final_status.json')) {
    if (Test-Path $file) {
      try { (Get-Content -Raw $file | ConvertFrom-Json) | Format-List phase,updated,detail | Out-String | Write-Host }
      catch { Write-Host "Reading $file ..." }
    }
  }
  Write-Host 'Latest epoch, loss and validation'
  foreach ($file in @('reports/fidelity_v3/queue.log','reports/fidelity_v3/final_queue.log')) {
    if (Test-Path $file) {
      Write-Host $file
      Get-Content $file -Tail 12
    }
  }
  Start-Sleep -Seconds 5
}

