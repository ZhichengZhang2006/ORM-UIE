#!/usr/bin/env bash
# High-epoch training & full 43-metric + SQUID + DUO evaluation pipeline for ORM-UIE v5_plus.
# Usage (when GPU is available):
#   nohup bash scripts/run_v5_plus_all.sh > logs/all_v5_plus.log 2>&1 < /dev/null &
set -euo pipefail

PY="${PY:-/home/user/Conda/HVI/bin/python}"
DATA_ROOT="${DATA_ROOT:-/home/user/UnderWaterDataset}"
RUN_ROOT="${RUN_ROOT:-runs/v5_plus}"
OUT_DIR="${OUT_DIR:-results}"

mkdir -p logs "${RUN_ROOT}" "${OUT_DIR}"

echo "=== [START ORM-UIE v5_plus] $(date -Is) ==="

echo "=== [0/7] Model & Metric Self-Check ==="
"$PY" -u -m v5.check --variants v5_plus

echo "=== [1/7] Train UIEB (400 epochs, strong anti-overfit reg) $(date -Is) ==="
"$PY" -u -m v5.train \
  --dataset UIEB --variant v5_plus --data-root "$DATA_ROOT" \
  --epochs 400 --batch-size 16 --lr 5e-4 --min-lr 1e-6 \
  --weight-decay 5e-4 --cutmix-prob 0.30 --clean-tail-ratio 0.15 \
  --val-every 4 --run-dir "${RUN_ROOT}/UIEB"

echo "=== [2/7] Train LSUI (360 epochs) $(date -Is) ==="
"$PY" -u -m v5.train \
  --dataset LSUI --variant v5_plus --data-root "$DATA_ROOT" \
  --epochs 360 --batch-size 32 --lr 8e-4 --min-lr 1e-6 \
  --weight-decay 1e-4 --cutmix-prob 0.25 --clean-tail-ratio 0.15 \
  --val-every 4 --run-dir "${RUN_ROOT}/LSUI"

echo "=== [3/7] Train UFO (450 epochs, unified 256x256) $(date -Is) ==="
"$PY" -u -m v5.train \
  --dataset UFO --variant v5_plus --data-root "$DATA_ROOT" \
  --epochs 450 --batch-size 16 --lr 8e-4 --min-lr 1e-6 \
  --weight-decay 2e-4 --cutmix-prob 0.25 --clean-tail-ratio 0.15 \
  --val-every 5 --run-dir "${RUN_ROOT}/UFO"

echo "=== [4/7] Train EUVP-s (400 epochs, unified 256x256) $(date -Is) ==="
"$PY" -u -m v5.train \
  --dataset EUVP-s --variant v5_plus --data-root "$DATA_ROOT" \
  --epochs 400 --batch-size 16 --lr 8e-4 --min-lr 1e-6 \
  --weight-decay 2e-4 --cutmix-prob 0.25 --clean-tail-ratio 0.15 \
  --val-every 5 --run-dir "${RUN_ROOT}/EUVP-s"

echo "=== [5/7] Train EUVP-d (240 epochs) $(date -Is) ==="
"$PY" -u -m v5.train \
  --dataset EUVP-d --variant v5_plus --data-root "$DATA_ROOT" \
  --epochs 240 --batch-size 32 --lr 5e-4 --min-lr 1e-6 \
  --weight-decay 5e-4 --cutmix-prob 0.30 --clean-tail-ratio 0.15 \
  --val-every 4 --run-dir "${RUN_ROOT}/EUVP-d"

echo "=== [6/7] Full 43-metric Evaluation (5 FR + CH60/U45/SQUID + DUO) $(date -Is) ==="
"$PY" -u -m v5.evaluate \
  --data-root "$DATA_ROOT" \
  --ckpt-dir "$RUN_ROOT" \
  --datasets UIEB LSUI UFO EUVP-s EUVP-d \
  --nr-datasets CH60 U45 SQUID \
  --nr-size 256 --nr-resize-mode square \
  --eval-duo \
  --out "${OUT_DIR}/final_v5_plus_43metrics.json"

echo "=== [7/7] Optional 8x TTA Evaluation $(date -Is) ==="
"$PY" -u -m v5.evaluate \
  --data-root "$DATA_ROOT" \
  --ckpt-dir "$RUN_ROOT" \
  --datasets UIEB LSUI UFO EUVP-s EUVP-d \
  --nr-datasets CH60 U45 SQUID \
  --nr-size 256 --nr-resize-mode square \
  --tta \
  --out "${OUT_DIR}/final_v5_plus_43metrics_tta.json"

echo "=== [DONE ORM-UIE v5_plus] $(date -Is) ==="
