#!/bin/bash
# Train GLC on Gazelle with auxiliary fixation supervision on Lonestar6 A100 GPUs.
#   sbatch scripts/gazelle_train_ls6.sbatch
# VENV overrides your environment at $GLC_WORKSPACE/envs/glc.
# Optional trailing cfg overrides take precedence, e.g. FIXATION.ENABLE False.
# Enabled fixation supervision also scores fixation labels on every validation split.
# Smoke test (tiny index, 1 epoch, ~minutes):
#   sbatch -t 00:30:00 scripts/gazelle_train_ls6.sbatch GAZELLE.INDEX_DIR $SCRATCH/gazelle_smoke/tiny_index \
#       SOLVER.MAX_EPOCH 1 OUTPUT_DIR $SCRATCH/gazelle_smoke/out
# CLIPS_PER_GPU (default: from GPU memory) sets TRAIN.BATCH_SIZE = CLIPS_PER_GPU * #GPUs.
# TEST.BATCH_SIZE is 6 per GPU (must divide by #GPUs; amd-rtx nodes have 8).
#SBATCH -J glc-gazelle
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -A CDA26011
#SBATCH -o %x-%j.out

set -euo pipefail
ROOT=${GLC_WORKSPACE:-/work/11980/wsashawn/stampede3}
VENV=${VENV:-$ROOT/envs/glc}
source "$VENV/bin/activate"
PYTHON="$VENV/bin/python"
cd "$ROOT/GLC"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -c 'import sys, torch, wandb; print(f"python={sys.executable} torch={torch.__version__} ({torch.__file__}) wandb={wandb.__version__}", flush=True)'
INDEX_DIR=${INDEX_DIR:-$ROOT/dataset/gazelle_index_fixation}
ANNOTATIONS_DIR=${ANNOTATIONS_DIR:-/work2/11913/maxwh/stampede3/data_jsons}

NUM_GPUS=$(nvidia-smi -L | wc -l)
nvidia-smi -L
# 64-frame clips need ~8.5 GB/clip with AMP: 8 clips fit 80-96 GB GPUs.
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk "NR==1")
DEFAULT_CLIPS=$(( GPU_MB >= 75000 ? 8 : GPU_MB >= 40000 ? 4 : 2 ))
CLIPS_PER_GPU=${CLIPS_PER_GPU:-$DEFAULT_CLIPS}
echo "gpus=$NUM_GPUS x ${GPU_MB} MB, clips/gpu=$CLIPS_PER_GPU"
# On the virtualized rtx-small nodes (v572-*, v573-*), NCCL's shared-memory/P2P transports
# crash with "illegal memory access"; fall back to its socket transport.
if [[ $(hostname) == v57[0-9]-* ]]; then
    export NCCL_SHM_DISABLE=1 NCCL_P2P_DISABLE=1
fi
# nproc reports 1 inside the job; size data workers from the node's CPU count.
CPUS=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
WORKERS=$(( CPUS / NUM_GPUS - 1 > 1 ? CPUS / NUM_GPUS - 1 : 1 ))
echo "cpus=$CPUS (nproc=$(nproc), affinity=$("$PYTHON" -c 'import os; print(len(os.sched_getaffinity(0)))')) workers/gpu=$WORKERS"
OUTPUT_DIR=${OUTPUT_DIR:-$SCRATCH/glc_gazelle/$SLURM_JOB_ID}
mkdir -p "$OUTPUT_DIR"

"$PYTHON" tools/run_net.py \
    --init_method tcp://localhost:$((10000 + SLURM_JOB_ID % 50000)) \
    --cfg "${CFG:-configs/Gazelle/MVIT_B_16x4_CONV.yaml}" \
    NUM_GPUS $NUM_GPUS \
    TRAIN.BATCH_SIZE $(( CLIPS_PER_GPU * NUM_GPUS )) \
    TEST.BATCH_SIZE $(( 6 * NUM_GPUS )) \
    DATA_LOADER.NUM_WORKERS $WORKERS \
    GAZELLE.INDEX_DIR "$INDEX_DIR" \
    GAZELLE.ANNOTATIONS_DIR "$ANNOTATIONS_DIR" \
    FIXATION.ENABLE True \
    FIXATION.LOSS_WEIGHT 1.0 \
    FIXATION.POS_WEIGHT 1.0 \
    OUTPUT_DIR "$OUTPUT_DIR" \
    "$@"
