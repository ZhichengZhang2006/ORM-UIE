$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$Host.UI.RawUI.WindowTitle = 'ORM-UIE V2 | Training and Validation'
$lastFrame = ''
while ($true) {
    try {
        $statePath = Join-Path $PSScriptRoot 'reports/matched/status.json'
        $lines = @('ORM-UIE V2 - Live Training / Validation', '', 'Matched seeds and training budgets for A0 versus frozen A1', '')
        if (Test-Path -LiteralPath $statePath) {
            $state = Get-Content -LiteralPath $statePath -Raw -Encoding UTF8 | ConvertFrom-Json
            $followupPath = Join-Path $PSScriptRoot 'reports/followup/status.json'
            if ($state.phase -eq 'completed' -and (Test-Path -LiteralPath $followupPath)) {
                $state = Get-Content -LiteralPath $followupPath -Raw -Encoding UTF8 | ConvertFrom-Json
            }
            $detail = $state.detail
            $lines += 'State      ' + $state.phase
            if ($state.phase -eq 'training') {
                $lines += 'Dataset    ' + $detail.dataset + '     Model ' + $detail.variant + '     Seed ' + $detail.seed
                $historyPath = Join-Path $PSScriptRoot ($detail.run + '/history.csv')
                if (Test-Path -LiteralPath $historyPath) {
                    $history = @(Import-Csv -LiteralPath $historyPath)
                    if ($history.Count -gt 0) {
                        $latest = $history[-1]
                        $cumulative = [int]$detail.cumulative_start + [int]$latest.epoch
                        $best = ($history | Measure-Object -Property val_psnr -Maximum).Maximum
                        $lines += ('Epoch      {0}/{1} in current stage    Total {2}/{3}' -f $latest.epoch,$detail.epochs,$cumulative,$detail.total)
                        $lines += ('Train loss {0:F6}    LR {1:G5}' -f [double]$latest.train_loss,[double]$latest.lr)
                        $lines += ('Val PSNR   {0:F4} dB     Best val {1:F4} dB' -f [double]$latest.val_psnr,[double]$best)
                        $lines += ('Memory     {0:F1} MiB peak allocated' -f [double]$latest.peak_allocated_mib)
                        $recent = @($history | Select-Object -Last 5)
                        $seconds = ($recent | ForEach-Object { [double]$_.train_seconds + [double]$_.val_seconds } | Measure-Object -Average).Average
                        $remaining = [TimeSpan]::FromSeconds($seconds * ([int]$detail.epochs-[int]$latest.epoch))
                        $lines += ('Time       {0:F1} seconds/epoch     Stage ETA {1:hh\:mm\:ss}' -f $seconds,$remaining)
                        $lines += '', 'Recent epochs'
                        foreach ($entry in ($history | Select-Object -Last 6)) {
                            $lines += ('  Epoch {0,3}   loss {1,10:F6}   val PSNR {2:F4} dB' -f [int]$entry.epoch,[double]$entry.train_loss,[double]$entry.val_psnr)
                        }
                    } else {
                        $lines += 'Preparing the first epoch. Validation will appear after it finishes.'
                    }
                } else {
                    $lines += 'Preparing model and GPU. Validation will appear after the first epoch.'
                }
            } elseif ($state.phase -eq 'testing') {
                $lines += 'Dataset    ' + $detail.dataset
                $lines += 'Checkpoint ' + $detail.checkpoint
                $lines += 'Scoring PSNR / SSIM / DeltaE00 / UIQM / UCIQE / NIQE'
            } elseif ($state.phase -eq 'detector_training') {
                $lines += 'Detector   ' + $detail.model + '     View ' + $detail.method
                $lines += ('Epoch      {0}/{1}' -f $detail.epoch,$detail.total)
                if ($null -ne $detail.val_map50) {
                    $lines += ('Val mAP50  {0:F4}    Val mAP50:95 {1:F4}' -f [double]$detail.val_map50,[double]$detail.val_map5095)
                } else {
                    $lines += 'Validation metrics appear at the end of each epoch.'
                }
                $lines += 'Logs       ' + $detail.run
            } elseif ($state.phase -in @('native_testing','keypoint_testing','duo_export')) {
                $lines += 'Dataset    ' + $detail.dataset + '    Method ' + $detail.method
                $lines += ('Image      {0}/{1}' -f $detail.image,$detail.total)
            } elseif ($state.phase -eq 'detector_testing') {
                $lines += 'Detector   ' + $detail.model + '    View ' + $detail.method
                $lines += 'Scoring independent DUO test split and COCO APsmall.'
            } elseif ($state.phase -eq 'profiling') {
                $lines += 'Resolution ' + $detail.side + 'x' + $detail.side
                $lines += 'Measuring full FP32 forward latency and peak memory.'
            } elseif ($state.phase -eq 'starting_task') {
                $lines += 'Task       ' + $detail.task
            } elseif ($state.phase -eq 'failed') {
                $lines += 'ERROR      ' + $detail.error
            } elseif ($state.phase -eq 'completed') {
                $lines += 'Completed. Reports are in reports/matched and reports/followup.'
            }
            if ($state.phase -notin @('completed','failed')) {
                if (-not (Get-Process -Id $state.pid -ErrorAction SilentlyContinue)) {
                    $lines += '', 'ATTENTION: Queue process has exited. Inspect reports/matched/queue_stderr.log'
                }
            }
        } else {
            $lines += 'Waiting for the matched-budget experiment queue to start.'
        }
        $resultPath = Join-Path $PSScriptRoot 'reports/matched/results.json'
        if (Test-Path -LiteralPath $resultPath) {
            $results = @(Get-Content -LiteralPath $resultPath -Raw -Encoding UTF8 | ConvertFrom-Json)
            $paired = @($results | Where-Object { $_.dataset -in @('UIEB','LSUI','UFO','EUVP-s','EUVP-d') })
            $unpaired = @($results | Where-Object { $_.dataset -in @('U45','C60') })
            $lines += '', ('Completed tests  Paired {0}/15    U45/C60 {1}/6' -f $paired.Count,$unpaired.Count)
        }
        $lines += '', 'Close this window to stop viewing. Training continues independently.'
        $frame = $lines -join [Environment]::NewLine
        if ($frame -ne $lastFrame) {
            Clear-Host
            Write-Host $frame
            Write-Host ('Refreshed {0:yyyy-MM-dd HH:mm:ss}' -f (Get-Date))
            $lastFrame = $frame
        }
    } catch {
        Write-Host ('Waiting for a stable progress snapshot. ' + $_.Exception.Message) -ForegroundColor Yellow
    }
    Start-Sleep -Seconds 3
}

