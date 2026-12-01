#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
commit="$(cat COMMIT)"
out="$here/results"
mkdir -p "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py=/home/user/Conda/CDF_FFT/bin/python
if [[ -e "$out/COMPLETE" ]]; then exit 0; fi
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$out/stages.log"; }
trap 'stage "FAILED exit=$? last=$BASH_COMMAND"' ERR
stage "D0-D3 UIEB/LSUI"
if [[ ! -e "$out/diagnostics/COMPLETE" ]]; then
    "$py" -m multiband_v3.diagnose --frozen frozen --out "$out/diagnostics"
fi
stage "D1 frozen DUO"
if [[ ! -e "$out/duo/COMPLETE" ]]; then
    PYTHONPATH="/home/user/Dete-UIE/deps:$here" "$py" -m multiband_v3.duo --frozen frozen --out "$out/duo"
fi
train() {
    local dataset="$1" arm="$2"
    stage "$dataset $arm"
    "$py" -m multiband_v3.train --dataset "$dataset" --arm "$arm" \
        --manifests frozen/manifests --out "$out/training/$dataset/$arm" \
        --calibration "$out/training/$dataset/shift_calibration.json" --commit "$commit"
}
for arm in R0 R1 R2; do train UIEB "$arm"; done
decision="$out/ui_eb_decision.json"
winner=$("$py" -m multiband_v3.select_run "$out/training/UIEB" --output "$decision")
if [[ -n "$winner" ]]; then
    train UIEB R3
    winner=$("$py" -m multiband_v3.select_run "$out/training/UIEB" --output "$decision")
    if [[ -n "$winner" ]]; then
        for dataset in LSUI EUVP-d; do
            train "$dataset" R0
            train "$dataset" "$winner"
        done
    fi
fi
stage "CORE COMPLETE"
touch "$out/COMPLETE"

