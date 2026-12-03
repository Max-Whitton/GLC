#!/bin/bash
# Train GLC (MViT-B) or GLC_VJEPA (frozen V-JEPA 2.1 ViT-L) on Gazelle on one Lonestar6 GPU node.
# Lonestar6 port of stampede3/GLC_vjepa21/scripts/gazelle_train{,_fixhead}.sbatch; see TRAINING_GUIDE.md.
#
#   NAME=vjepa_8x8_fix sbatch -A <ls6 alloc> train_ls6.sbatch [cfg overrides, e.g. SOLVER.MAX_EPOCH 2]
#   CFG=configs/Gazelle/MVIT_B_8x8_CONV_FIX.yaml NAME=glc_8x8_fix sbatch -A <ls6 alloc> train_ls6.sbatch
#   SPLIT_SET=353val NAME=vjepa_8x8_fix_353val sbatch -A <ls6 alloc> train_ls6.sbatch
#   SMOKE=1 sbatch -A <ls6 alloc> -t 00:30:00 train_ls6.sbatch      # build the model, time a few steps, exit
#
# Env vars (all optional except NAME for a real run):
#   CFG            config, relative to the GLC_vjepa21 clone (default: the V-JEPA 8x8 fixation-head config)
#   NAME           run name; OUTPUT_DIR defaults to $SCRATCH/glc_runs/$NAME (ls6 scratch: not visible from
#                  Stampede3; copy the checkpoint you keep to /work2)
#   OUTPUT_DIR     overrides the above. Resubmitting with the same OUTPUT_DIR resumes (TRAIN.AUTO_RESUME).
#   SPLIT_SET      "orig" (default) or "353val" (experiment 353 moved into val_exp)
#   CLIPS_PER_GPU  default 8 for V-JEPA (20 GB/GPU at 8 clips), else from GPU memory as on Stampede3
#   GPUS           use only this many of the node's GPUs (GPUS=2 + 8 clips = Stampede3's global batch 16)
#   FIX_HEAD       1 (default) trains the fixation head with class-balanced BCE weights; 0 = gaze only
#SBATCH -J glc-train
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o /work2/11913/maxwh/ls6/handoff/logs/%x-%j.out

set -euo pipefail
ROOT=/work2/11913/maxwh/stampede3
ENVS=${ENVS:-/work2/11913/maxwh/ls6/envs}
CODE=${CODE:-$ROOT/GLC_vjepa21}  # (CODE= overrides, e.g. the GLC_vjepa21_speech worktree) has both GLC_Gaze (MViT) and GLC_VJEPA; GLC/ is the older MViT-only copy
CFG=${CFG:-configs/Gazelle/VJEPA21_L_8x8_FIX.yaml}
source $ENVS/glc/bin/activate
cd $CODE
export PYTHONPATH=$CODE

if [ -n "${GPUS:-}" ]; then export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((GPUS - 1))); fi  # use only the first GPUS
NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())"); nvidia-smi -L
if [ -n "${SMOKE:-}" ]; then
  python tools/vjepa_smoke.py --cfg $CFG --batch 1 4 8
  exit
fi

case "${SPLIT_SET:-orig}" in
  orig)   INDEX=$ROOT/gazelle/index_fix720;        FIX_LABELS=$ROOT/gazelle/fixation_labels_neon ;;
  353val) INDEX=$ROOT/gazelle/index_fix720_353val; FIX_LABELS=$ROOT/gazelle/fixation_labels_neon_353val ;;
  *) echo "SPLIT_SET must be orig or 353val"; exit 1 ;;
esac

GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [[ $CFG == *VJEPA* ]]; then DEFAULT_CLIPS=8
else DEFAULT_CLIPS=$(( GPU_MB >= 75000 ? 8 : GPU_MB >= 40000 ? 4 : 2 ))  # 64-frame MViT clips need ~8.5 GB each
fi
CLIPS_PER_GPU=${CLIPS_PER_GPU:-$DEFAULT_CLIPS}
CPUS=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
WORKERS=$(( CPUS / NUM_GPUS - 1 > 1 ? CPUS / NUM_GPUS - 1 : 1 ))
WORKERS=$(( WORKERS > 16 ? 16 : WORKERS ))
OUTPUT_DIR=${OUTPUT_DIR:-$SCRATCH/glc_runs/${NAME:?set NAME (run name) or OUTPUT_DIR}}
mkdir -p "$OUTPUT_DIR"

FIX_ARGS=(FIX_HEAD.ENABLE False)
if [ "${FIX_HEAD:-1}" = 1 ]; then
  # BCE weight(c) = 0.5 / share(c) from the training labels, as gazelle_train_fixhead.sbatch does
  W=$(python -c "import json; p=json.load(open('$FIX_LABELS/train.json'))['fixation_share']; print(f'[{0.5/(1-p):.4f}, {0.5/p:.4f}]')")
  FIX_ARGS=(FIX_HEAD.ENABLE True GAZELLE.FIX_LABELS_DIR "$FIX_LABELS" FIX_HEAD.CLASS_WEIGHTS "$W")
fi
echo "cfg=$CFG split_set=${SPLIT_SET:-orig} gpus=$NUM_GPUS x ${GPU_MB} MB clips/gpu=$CLIPS_PER_GPU" \
     "batch=$(( CLIPS_PER_GPU * NUM_GPUS )) workers/gpu=$WORKERS out=$OUTPUT_DIR fix=${FIX_ARGS[*]}"

python tools/run_net.py \
    --init_method tcp://localhost:$((10000 + SLURM_JOB_ID % 50000)) \
    --cfg $CFG \
    NUM_GPUS $NUM_GPUS \
    TRAIN.BATCH_SIZE $(( CLIPS_PER_GPU * NUM_GPUS )) \
    TEST.BATCH_SIZE $(( 6 * NUM_GPUS )) \
    DATA_LOADER.NUM_WORKERS $WORKERS \
    GAZELLE.INDEX_DIR "$INDEX" \
    "${FIX_ARGS[@]}" \
    OUTPUT_DIR "$OUTPUT_DIR" \
    "$@"
