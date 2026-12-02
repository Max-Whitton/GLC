#!/bin/bash
# Evaluate a trained GLC checkpoint on Gazelle splits (test pass, one split at a time).
#   CKPT=/path/checkpoint.pyth INDEX_DIR=/path/index OUT=/path/out \
#       sbatch -p rtx-small scripts/gazelle_eval.sbatch [split ...]   (default: all three val splits)
# Use the training CFG (including LoRA settings). FIXATION_ENABLE=False tests legacy checkpoints.
# For a local CPU check: NUM_GPUS=0 ... bash scripts/gazelle_eval.sbatch val_kid
#SBATCH -J glc-eval
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A CDA26011
#SBATCH -o %x-%j.out

set -euo pipefail
# Slurm copies the script to its spool; use the submission directory there.
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
if [[ -n "${VENV:-}" ]]; then
    source "$VENV/bin/activate"
elif [[ -f "$ROOT/../envs/glc/bin/activate" ]]; then
    source "$ROOT/../envs/glc/bin/activate"
fi
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
: "${CKPT:?Set CKPT to a trained checkpoint}"
: "${INDEX_DIR:?Set INDEX_DIR to an index rebuilt from fixation annotations}"
: "${OUT:?Set OUT to the evaluation output directory}"
CFG=${CFG:-configs/Gazelle/MVIT_B_16x4_CONV.yaml}
FIXATION_ENABLE=${FIXATION_ENABLE:-True}

if [[ -z "${NUM_GPUS+x}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        NUM_GPUS=$(nvidia-smi -L | wc -l)
    else
        NUM_GPUS=0
    fi
fi
if [[ $(hostname) == v57[0-9]-* ]]; then
    export NCCL_SHM_DISABLE=1 NCCL_P2P_DISABLE=1
fi
CPUS=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
if (( NUM_GPUS == 0 )); then
    echo "CPU evaluation (NUM_GPUS=0); use a tiny index for local smoke tests."
    WORKERS=${WORKERS:-0}
    BATCH_SIZE=${BATCH_SIZE:-1}
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
    export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
else
    WORKERS=${WORKERS:-$(( CPUS / NUM_GPUS - 1 > 1 ? CPUS / NUM_GPUS - 1 : 1 ))}
    BATCH_SIZE=${BATCH_SIZE:-$(( 4 * NUM_GPUS ))}
fi
SPLITS=("$@")
[[ ${#SPLITS[@]} -eq 0 ]] && SPLITS=(val_chunk val_kid val_exp)

for split in "${SPLITS[@]}"; do
    echo "== $split"
    mkdir -p "$OUT/$split"
    python tools/run_net.py \
        --init_method tcp://localhost:$((10000 + (${SLURM_JOB_ID:-0} + RANDOM) % 50000)) \
        --cfg "$CFG" \
        NUM_GPUS $NUM_GPUS \
        TRAIN.ENABLE False \
        TEST.ENABLE True \
        TEST.BATCH_SIZE "$BATCH_SIZE" \
        TEST.CHECKPOINT_FILE_PATH "$CKPT" \
        FIXATION.ENABLE "$FIXATION_ENABLE" \
        GAZELLE.INDEX_DIR "$INDEX_DIR" \
        GAZELLE.TEST_SPLIT "$split" \
        DATA_LOADER.NUM_WORKERS $WORKERS \
        LOG_MODEL_INFO False \
        OUTPUT_DIR "$OUT/$split"
    grep '"split": "test_final"' "$OUT/$split/stdout.log" | tail -1
done
