#!/bin/bash
# Gaze paths of the two dataset_v2 runs on the v2 val splits (tools/glc_v2_paths.py), one model per GPU (needs 2).
# Resumable: a split with DONE is skipped. Output runs/v2utt_eval/paths/<model>/<split>/{com,peak,sample}, DONE.
# Checkpoints: runs/glc_vjepa21_{v2utt,v2utt_speech}/checkpoints/checkpoint_epoch_00015.pyth (on /work2).
#   Stampede3: sbatch -x v572-222,v572-224,v572-214 paths.sbatch
#   Lonestar6: ENVS=/work2/11913/maxwh/ls6/envs sbatch -p gpu-a100-dev -A <ls6 alloc> paths.sbatch
#   (ENVS: folder holding the glc venv; default the Stampede3 envs)
#SBATCH -J v2utt-paths
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A CDA26011
#SBATCH -o logs/%x-%j.out
set -uo pipefail
ROOT=/work2/11913/maxwh/stampede3
source ${ENVS:-$ROOT/envs}/glc/bin/activate
cd $ROOT/runs/v2utt_eval; mkdir -p logs
TOOL=$ROOT/GLC_vjepa21/tools/glc_v2_paths.py
K=$ROOT/runs
run() {  # gpu name code cfg ckpt
  for split in val_kid val_chunk val_exp; do
    O=$ROOT/runs/v2utt_eval/paths/$2/$split
    [ -e $O/DONE ] && continue
    (cd $3 && CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$3 python $TOOL --cfg $4 --ckpt $5 --split $split --out $O) \
      > logs/paths_$2_$split.log 2>&1 || echo "FAILED $2 $split"
  done
}
run 0 v2utt $ROOT/GLC_vjepa21 configs/Gazelle/VJEPA21_L_8x8_FIX_V2UTT.yaml $K/glc_vjepa21_v2utt/checkpoints/checkpoint_epoch_00015.pyth &
run 1 v2utt_speech $ROOT/GLC_vjepa21_speech configs/Gazelle/VJEPA21_L_8x8_FIX_V2UTT_SPEECH.yaml $K/glc_vjepa21_v2utt_speech/checkpoints/checkpoint_epoch_00015.pyth &
wait
ls $ROOT/runs/v2utt_eval/paths/*/*/DONE
