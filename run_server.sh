#!/bin/sh
set -eu
cd /home/user/orm_joint_v4_20261203
export ORM_DATA_PROJECT=/home/user/orm_uie_v31_20261203
export PYTHONPATH=.
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
PY=/home/user/Conda/CDF_FFT/bin/python
"$PY" -u -m joint.verify_data
"$PY" -u -m joint.check
if [ ! -f results/equivariance_components_P4.json ]; then
  "$PY" -u -m joint.diagnose
fi
exec "$PY" -u -m joint.run
