#!/usr/bin/env bash
# Gold-standard unified-hyperparameter training & rigorous evaluation for ORM-UIE v5_gold.
# Unified recipe: lr=6e-4, min_lr=1e-6, wd=2e-4, cutmix=0.25, clean_tail=0.15,
# clean 5-family loss (w_charb=1.0, w_mse=0.5, w_logmse=0, w_ssim_box5=0, w_ssim_gauss11=0.35).
set -euo pipefail

PY="${PY:-/home/user/Conda/HVI/bin/python}"
DATA_ROOT="${DATA_ROOT:-/home/user/UnderWaterDataset}"
RUN_ROOT="${RUN_ROOT:-runs/v5_gold}"
OUT_DIR="${OUT_DIR:-results/v5_gold}"

mkdir -p logs "${RUN_ROOT}" "${OUT_DIR}"

echo "=== [START ORM-UIE v5_gold GOLD-STANDARD PIPELINE] $(date -Is) ==="

echo "=== [0/8] CUDA Self-Check (Params, FLOPs, Latency, Lab Parity, Ablation Switches) ==="
"$PY" -u -m v5.check --variants v5_gold

COMMON_ARGS="--variant v5_gold --data-root ${DATA_ROOT} --lr 6e-4 --min-lr 1e-6 --weight-decay 2e-4 --cutmix-prob 0.25 --clean-tail-ratio 0.15 --seed 42"

echo "=== [1/8] Train UIEB (180 ep) $(date -Is) ==="
"$PY" -u -m v5.train --dataset UIEB $COMMON_ARGS --epochs 180 --batch-size 16 --val-every 4 --run-dir "${RUN_ROOT}/UIEB"

echo "=== [2/8] Train LSUI (320 ep) $(date -Is) ==="
"$PY" -u -m v5.train --dataset LSUI $COMMON_ARGS --epochs 320 --batch-size 32 --val-every 4 --run-dir "${RUN_ROOT}/LSUI"

echo "=== [3/8] Train UFO (360 ep, single-pass 256x256) $(date -Is) ==="
"$PY" -u -m v5.train --dataset UFO $COMMON_ARGS --epochs 360 --batch-size 16 --val-every 5 --run-dir "${RUN_ROOT}/UFO"

echo "=== [4/8] Train EUVP-s (360 ep, single-pass 256x256) $(date -Is) ==="
"$PY" -u -m v5.train --dataset EUVP-s $COMMON_ARGS --epochs 360 --batch-size 16 --val-every 5 --run-dir "${RUN_ROOT}/EUVP-s"

echo "=== [5/8] Train EUVP-d (160 ep) $(date -Is) ==="
"$PY" -u -m v5.train --dataset EUVP-d $COMMON_ARGS --epochs 160 --batch-size 32 --val-every 4 --run-dir "${RUN_ROOT}/EUVP-d"

echo "=== [6/8] Main Eval: Unified 256x256 (5 FR + CH60/U45 + DUO Enh & Raw + Energy) $(date -Is) ==="
"$PY" -u -m v5.evaluate \
  --data-root "$DATA_ROOT" \
  --ckpt-dir "$RUN_ROOT" \
  --datasets UIEB LSUI UFO EUVP-s EUVP-d \
  --nr-datasets CH60 U45 \
  --nr-size 256 --nr-resize-mode square \
  --eval-mode unified256 \
  --eval-duo --eval-duo-raw --eval-components \
  --out "${OUT_DIR}/final_v5_gold_unified256.json"

echo "=== [7/8] Decoupling Eval: Native 320x240 on UFO & EUVP-s $(date -Is) ==="
"$PY" -u -m v5.evaluate \
  --data-root "$DATA_ROOT" \
  --ckpt-dir "$RUN_ROOT" \
  --datasets UFO EUVP-s \
  --skip-nr --eval-mode native \
  --out "${OUT_DIR}/final_v5_gold_native_ufo_euvps.json"

echo "=== [8/8] SQUID-57 + Real Stereo Matching + CH60/U45 short_side=256 $(date -Is) ==="
STEREO_ARG=""
if [ -d "/home/user/orm_v5_20261210/squid_stereo_57" ]; then
  STEREO_ARG="--squid-stereo-dir /home/user/orm_v5_20261210/squid_stereo_57"
fi
"$PY" -u -m v5.evaluate \
  --data-root /home/user/orm_v5_20261210/squid_rgb_57 \
  --ckpt "${RUN_ROOT}/UIEB/best_ema.pt" \
  --datasets \
  --nr-datasets SQUID \
  --nr-size 256 --nr-resize-mode square \
  $STEREO_ARG \
  --out "${OUT_DIR}/final_v5_gold_squid57.json"

"$PY" -u -m v5.evaluate \
  --data-root "$DATA_ROOT" \
  --ckpt "${RUN_ROOT}/UIEB/best_ema.pt" \
  --datasets \
  --nr-datasets CH60 U45 \
  --nr-size 256 --nr-resize-mode short_side \
  --out "${OUT_DIR}/final_v5_gold_nr_shortside.json"

echo "=== [DONE ORM-UIE v5_gold] $(date -Is) ==="
