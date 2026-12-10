#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
python_bin="${V31_PYTHON:-/home/user/Conda/CDF_FFT/bin/python}"
exec 9>logs/pilot.lock
flock -n 9
mkdir -p results/v31
run_one() {
  local dataset="$1" name="$2" recipe="$3"
  shift 3
  local out="results/v31/$dataset/$name"
  mkdir -p "$out"
  echo "$(date -Is) $dataset $name"
  "$python_bin" -m v3_1.train --dataset "$dataset" --name "$name" --recipe "$recipe" --out "$out" "$@" 2>&1 | tee -a "$out/train.log"
}
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
for name in E0 E1 E2 E3; do
  for dataset in UIEB LSUI EUVP-d; do
    run_one "$dataset" "$name" "$name"
  done
done
winner=$("$python_bin" -m v3_1.select E0-E3)
for dataset in UIEB LSUI EUVP-d; do
  run_one "$dataset" E4 "$winner" --hard
done
"$python_bin" -m v3_1.select E4
echo "$(date -Is) PILOT COMPLETE"
