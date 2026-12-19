#!/usr/bin/env bash
# Controlled ablation matrix (architecture + loss) and 3-seed statistical significance on UIEB.
set -euo pipefail

if [ -z "${PY:-}" ]; then
  if [ -x "/home/user/OHR/env/bin/python" ]; then
    PY="/home/user/OHR/env/bin/python"
  elif [ -x "/home/user/Conda/HVI/bin/python" ]; then
    PY="/home/user/Conda/HVI/bin/python"
  else
    PY="/home/user/Conda/CDF_FFT/bin/python"
  fi
fi
if [ -z "${DATA_ROOT:-}" ]; then
  if [ -d "/home/user/UnderWaterDataset" ]; then
    DATA_ROOT="/home/user/UnderWaterDataset"
  else
    DATA_ROOT="/home/user/UnderWasterDataset"
  fi
fi
ABL_ROOT="${ABL_ROOT:-runs/v5_gold_ablations}"
OUT_DIR="${OUT_DIR:-results/v5_gold/ablations}"
if [ -d "${PWD}/extra_deps" ]; then
  export PYTHONPATH="${PWD}/extra_deps:${PYTHONPATH:-}"
fi

mkdir -p logs "${ABL_ROOT}" "${OUT_DIR}"

BASE="--dataset UIEB --variant v5_gold --data-root ${DATA_ROOT} --epochs 180 --batch-size 16 --lr 6e-4 --min-lr 1e-6 --weight-decay 2e-4 --cutmix-prob 0.25 --clean-tail-ratio 0.15 --val-every 4"

run_one() {
  local name="$1"
  shift
  echo "=== [ABLATION ${name}] $(date -Is) ==="
  "$PY" -u -m v5.train $BASE --run-dir "${ABL_ROOT}/${name}" "$@"
  "$PY" -u -m v5.evaluate \
    --data-root "$DATA_ROOT" \
    --ckpt "${ABL_ROOT}/${name}/best_ema.pt" \
    --datasets UIEB --skip-nr --eval-components \
    --out "${OUT_DIR}/${name}.json"
}

# Architecture ablations (strictly controlled vs main runs/v5_gold/UIEB seed=42)
run_one "A0_no_optical"      --seed 42 --no-optical
run_one "A2_no_global_tone"  --seed 42 --no-global-tone
run_one "A3_no_spectral"     --seed 42 --no-spectral
run_one "A4_no_multiscale"   --seed 42 --no-multiscale
run_one "A5_no_refine"       --seed 42 --no-refine

# Loss ablations
run_one "L1_mse_only_no_logmse" --seed 42 --w-mse 0.5 --w-logmse 0.0
run_one "L2_no_color"           --seed 42 --w-lab 0.0 --w-sam 0.0
run_one "L3_no_vgg"             --seed 42 --w-vgg 0.0

# Multi-seed significance (combine with main seed=42 for 3-seed mean +/- std)
run_one "S2_seed123"         --seed 123
run_one "S3_seed2026"        --seed 2026

echo "=== [ALL ABLATIONS & MULTI-SEED DONE] $(date -Is) ==="
