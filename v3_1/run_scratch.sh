#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD"
exec 9>logs/scratch.lock
flock -n 9
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
python_bin="${V31_PYTHON:-/home/user/Conda/CDF_FFT/bin/python}"
mkdir -p scratch_protocol
for module in "$base"/*.py "$base"/v3_1; do
  ln -sfn "$module" "scratch_protocol/$(basename "$module")"
done
"$python_bin" -m v3_1.scratch_split --data /home/user/UnderWaterDataset --out scratch_protocol UIEB LSUI EUVP-d UFO EUVP-s
selection="$base/results/v31/scratch_selection.json"
until test -s "$selection"; do
  if ! flock -n "$base/logs/pilot.lock" true; then
    sleep 60
  else
    echo 'Pilot exited without a scratch recipe'
    exit 1
  fi
done
recipe=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["recipe"])' "$selection")
hard=$("$python_bin" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["hard"]))' "$selection")
cd scratch_protocol
run_pair() {
  local dataset="$1" seed="$2" root="$3"
  local hard_args=()
  if [[ "$hard" == 1 ]]; then hard_args+=(--hard); fi
  mkdir -p "$root/$dataset/F0" "$root/$dataset/F1"
  "$python_bin" -m v3_1.train --dataset "$dataset" --name F0 --recipe E0 --seed "$seed" --scratch --steps 60000 --val-every 1000 --out "$root/$dataset/F0" 2>&1 | tee -a "$root/$dataset/F0/train.log"
  "$python_bin" -m v3_1.train --dataset "$dataset" --name F1 --recipe "$recipe" --seed "$seed" --scratch --steps 60000 --val-every 1000 --out "$root/$dataset/F1" "${hard_args[@]}" 2>&1 | tee -a "$root/$dataset/F1/train.log"
}
for dataset in UIEB LSUI; do
  run_pair "$dataset" 42 results/v31
done
"$python_bin" -m v3_1.select F
if "$python_bin" -c 'import json, sys; sys.exit(not json.load(open("results/v31/scratch_comparison.json"))["qualified"])'; then
  run_pair EUVP-d 42 results/v31
fi
echo "$(date -Is) SCRATCH PILOT COMPLETE"
