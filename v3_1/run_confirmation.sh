#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD"
exec 9>logs/confirmation.lock
flock -n 9
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
py="${V31_PYTHON:-/home/user/Conda/CDF_FFT/bin/python}"
until grep -q 'SCRATCH PILOT COMPLETE$' logs/scratch.log; do
  if ! flock -n "$base/logs/scratch.lock" true; then sleep 60; else
    echo 'Scratch stage exited without completion'
    exit 1
  fi
done
cd scratch_protocol
if ! "$py" -c 'import json,sys; sys.exit(not json.load(open("results/v31/scratch_comparison.json"))["qualified"])'; then
  echo 'Stopped at the registered scratch qualification gate.'
  exit 0
fi
"$py" -c 'from pathlib import Path; from runtime_local import write_json; from v3_1.select import assess,PILOTS; write_json("results/v31/scratch_expansion.json",assess(Path("results/v31"),"F1","F0",PILOTS))'
if ! "$py" -c 'import json,sys; sys.exit(not json.load(open("results/v31/scratch_expansion.json"))["qualified"])'; then
  echo 'Stopped after EUVP-d confirmation: candidate did not pass three-dataset validation.'
  exit 0
fi
selection="$base/results/v31/scratch_selection.json"
recipe=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["recipe"])' "$selection")
hard=$("$py" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["hard"]))' "$selection")
for seed in 42 123 2026; do
  for dataset in UIEB LSUI EUVP-d UFO EUVP-s; do
    for method in F0 F1; do
      out="results/confirmation/s$seed/$dataset/$method"
      mkdir -p "$(dirname "$out")"
      prior="results/v31/$dataset/$method"
      if [[ "$seed" == 42 && -f "$prior/summary.json" && ! -e "$out" ]]; then
        ln -s "$PWD/$prior" "$out"
      fi
      if [[ ! -f "$out/summary.json" ]]; then
        name=E0
        options=()
        if [[ "$method" == F1 ]]; then
          name="$recipe"
          if [[ "$hard" == 1 ]]; then options+=(--hard); fi
        fi
        mkdir -p "$out"
        "$py" -m v3_1.train --dataset "$dataset" --name "$method" --recipe "$name" --seed "$seed" --scratch --steps 60000 --val-every 1000 --out "$out" "${options[@]}" 2>&1 | tee -a "$out/train.log"
      fi
    done
  done
done
"$py" -m v3_1.final_quality --root results/confirmation --out results/final_quality
echo "$(date -Is) CONFIRMATION COMPLETE"
