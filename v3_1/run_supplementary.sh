#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD"
exec 9>logs/supplementary.lock
flock -n 9
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="/home/user/Dete-UIE/deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
py="${V31_PYTHON:-/home/user/Conda/CDF_FFT/bin/python}"
until grep -q 'CONFIRMATION COMPLETE$' logs/confirmation.log; do
  if ! flock -n "$base/logs/confirmation.lock" true; then sleep 60; else
    echo 'Confirmation finished without a final checkpoint set.'
    exit 0
  fi
done
cd scratch_protocol
for dataset in U45 C60; do
  ln -sfn "$base/manifests/$dataset" "manifests/$dataset"
done
"$py" -m v3_1.supplementary --history "$base" --results results/final_quality
echo "$(date -Is) SUPPLEMENTARY COMPLETE"
