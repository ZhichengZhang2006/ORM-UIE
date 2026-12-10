#!/usr/bin/env bash
set -euo pipefail
root=/home/user/multiband_v3_20261202
source_root="$root/r4_source"
cd "$source_root"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python=/home/user/Conda/CDF_FFT/bin/python
"$python" -m multiband_v3.train --dataset UIEB --arm R4 --manifests "$root/frozen/manifests" \
  --out "$root/results/training/UIEB/R4" --calibration "$root/results/training/UIEB/shift_calibration.json" \
  --commit "$(cat COMMIT)"
"$python" mb3_profile.py --frozen "$root/frozen" --runs "$root/results/training/UIEB" \
  --output "$root/results/efficiency.json"
touch "$root/results/R4_AND_PROFILE_COMPLETE"

