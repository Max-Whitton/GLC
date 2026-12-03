#!/bin/bash
# Build the venvs the ls6 eval needs (glc, fixation, gazeflow), in /work2/11913/maxwh/ls6/envs (run once, on an ls6 login node).
# The Stampede3 venvs can't be reused: they point at Stampede3's /opt/apps/python/3.12.11.
# Needs Python >= 3.11 (pandas 3.0.6); the Stampede3 envs are 3.12.11. If ls6 has no such module,
# use `uv venv --python 3.12` or a conda/miniforge Python instead of the module.
set -euo pipefail
H=/work2/11913/maxwh/ls6/handoff
ENVS=/work2/11913/maxwh/ls6/envs
PY=${PY:-python3}          # e.g. after `module load python3/3.12...`; check with `module spider python3`
$PY --version
mkdir -p $ENVS

build_gazeflow() {  # only for gazeflow_samples_ls6.sbatch
  $PY -m venv $ENVS/gazeflow
  $ENVS/gazeflow/bin/pip install -q --upgrade pip
  $ENVS/gazeflow/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cu128 -r $H/requirements_gazeflow.txt
  $ENVS/gazeflow/bin/python -c "import torch, transformers; print('gazeflow ok', torch.__version__)"
}
if [ "${1:-}" = gazeflow ]; then build_gazeflow; exit 0; fi   # `bash setup_envs_ls6.sh gazeflow`: just this env

# glc: torch 2.7.1 + cu128 wheels (A100 needs a driver >= 570 for cu128; if `nvidia-smi` on a GPU node
# shows an older driver, swap torch/torchvision to the +cu126 builds and the cu126 index)
$PY -m venv $ENVS/glc
$ENVS/glc/bin/pip install -q --upgrade pip
$ENVS/glc/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cu128 -r $H/requirements_glc.txt

# fixation: the Neon fixation detector's dependencies (its code is read from stampede3/fixation/src)
$PY -m venv $ENVS/fixation
$ENVS/fixation/bin/pip install -q --upgrade pip
$ENVS/fixation/bin/pip install -q -r $H/requirements_fixation.txt

$ENVS/glc/bin/python -c "import torch, cv2, fvcore; print('glc ok', torch.__version__)"
$ENVS/fixation/bin/python -c "import cv2, pandas, scipy, fs; print('fixation ok')"
[ -d $ENVS/gazeflow ] || build_gazeflow
