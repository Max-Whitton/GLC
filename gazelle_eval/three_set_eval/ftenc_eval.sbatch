#!/bin/bash
# Three-set eval of the fine-tuned-encoder run (job 3785211, configs/Gazelle/VJEPA21_L_8x8_FIX_FTENC.yaml), started
# automatically when training ends (sbatch -d afterok:3785211). On the rtx-small node (2 GPUs):
#   1. copy the epoch-15 checkpoint to runs/glc_vjepa21_8x8_fix_ftenc/checkpoints/
#   2. sampled-frame paths (sets A, B), val_kid, val_exp, val_chunk -> ftenc_sampled/<split>/ + DONE
#   3. tiled paths (set C) -> ftenc_tiled/<split>/ + DONE
# The nine CPU scoring jobs (score3.sbatch, one per split x set, spr) are submitted from a login node with
# -d afterany:<this job>; each rewrites scores/report3.{md,csv} when it ends. Resumable: resubmit without -d;
# finished splits (DONE) and finished clips are skipped.
#SBATCH -J ftenc-eval
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 24:00:00
#SBATCH -A CDA26011
#SBATCH -o /work2/11913/maxwh/stampede3/runs/glc_paths_3sets/logs/%x-%j.out
set -uo pipefail
export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
ROOT=/work2/11913/maxwh/stampede3; R=$ROOT/runs/glc_paths_3sets
CFG=configs/Gazelle/VJEPA21_L_8x8_FIX_FTENC.yaml
SRC=/scratch/11913/maxwh/glc_vjepa21/8x8_fix_ftenc/checkpoints/checkpoint_epoch_00015.pyth
D=$ROOT/runs/glc_vjepa21_8x8_fix_ftenc/checkpoints; CK=$D/checkpoint_epoch_00015.pyth
echo "ftenc-eval start $(hostname) $(date)"
mkdir -p $D $R/logs
[ -e $CK ] || { [ -e $SRC ] || { echo "no epoch-15 checkpoint at $SRC"; exit 1; }; cp $SRC $D/.part && mv $D/.part $CK && echo "checkpoint copied"; }
cd $ROOT/GLC_vjepa21
paths() {   # $1 = sampled | tiled
  local S O g ok pids
  for S in val_kid val_exp val_chunk; do
    O=$R/ftenc_$1/$S; [ -e $O/DONE ] && continue
    echo "=== $1 $S start $(date)"; pids=()
    for g in 0 1; do
      CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$ROOT/GLC_vjepa21 $ROOT/envs/glc/bin/python tools/glc_gazelle_paths.py \
        --cfg $CFG --ckpt $CK --out $O --split $S --frames $1 --shard $g/2 >> $R/logs/ftenc_${1}_${S}_$g.log 2>&1 &
      pids+=($!)
    done
    ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
    if [ $ok = 1 ]; then date > $O/DONE; echo "=== $1 $S done $(date)"; else echo "=== $1 $S FAILED $(date) (see logs/ftenc_${1}_${S}_*.log)"; fi
  done
}
paths sampled
paths tiled
echo "ftenc-eval end $(date); scoring jobs: squeue -u $USER -n score3-...; tables: $R/scores/report3.md"
