#!/bin/bash
# Runs on v572-234 inside Stampede3 job 3724345 (started over ssh with setsid nohup, survives logout).
# 1. waits for the 64x1 training (bash pid 308136) to exit
# 2. if epoch 15 exists: v64 gaze paths (FRAMES=sampled = every frame for 64x1) for val_kid, val_exp, val_chunk
#    on both GPUs -> runs/glc_paths_3sets/v64_sampled/<split>/ with DONE markers
# 3. copies the epoch-15 checkpoint to /work2 (LS6's 3sets-v64-* tasks wait for it, then skip splits with DONE)
# 4. scancel 3724345 (its batch script is SIGSTOPped; the node would otherwise idle until Thu 1:26 pm EST)
# Log: runs/glc_paths_3sets/logs/v64_watch.out
export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
ROOT=/work2/11913/maxwh/stampede3; R=$ROOT/runs/glc_paths_3sets
SRC=/scratch/11913/maxwh/glc_vjepa21/64x1_fix_frozen/checkpoints/checkpoint_epoch_00015.pyth
DST=$ROOT/runs/glc_vjepa21_64x1_fix/checkpoints/checkpoint_epoch_00015.pyth
echo "v64_watch start $(date)"
while kill -0 308136 2>/dev/null; do sleep 60; done
echo "training exited $(date)"
if [ ! -e $SRC ]; then echo "no epoch-15 checkpoint: $SRC; leaving job 3724345 running"; exit 1; fi
sleep 30
cd $ROOT/GLC_vjepa21
for S in val_kid val_exp val_chunk; do
  O=$R/v64_sampled/$S
  [ -e $O/DONE ] && continue
  echo "=== $S start $(date)"
  pids=()
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$ROOT/GLC_vjepa21 $ROOT/envs/glc/bin/python tools/glc_gazelle_paths.py \
      --cfg configs/Gazelle/VJEPA21_L_64x1_FIX.yaml --ckpt $SRC --out $O --split $S --frames sampled --shard $g/2 \
      > $R/logs/v64_paths_${S}_$g.log 2>&1 &
    pids+=($!)
  done
  ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  if [ $ok = 1 ]; then date > $O/DONE; echo "=== $S done $(date)"; else echo "=== $S FAILED $(date) (see logs/v64_paths_${S}_*.log)"; fi
done
mkdir -p $(dirname $DST); cp $SRC $DST.part && mv $DST.part $DST && echo "checkpoint copied to $DST $(date)"
cp /scratch/11913/maxwh/glc_vjepa21/64x1_fix_frozen/stdout.log $ROOT/runs/dashboard/v64_stdout.log
echo "scancel 3724345 $(date)"; scancel 3724345
