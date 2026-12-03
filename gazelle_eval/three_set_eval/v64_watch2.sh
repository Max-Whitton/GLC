#!/bin/bash
# Replaces v64_watch.sh (killed 2026-11-18 2:25 pm CST at the user's request: do NOT cancel job 3724345).
# Waits for the running val_exp shard (pid 409015), then (re)runs v64 paths for every split without DONE
# (resumable: finished clips are skipped), marks DONE, copies the epoch-15 checkpoint to /work2. No scancel.
export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
ROOT=/work2/11913/maxwh/stampede3; R=$ROOT/runs/glc_paths_3sets
SRC=/scratch/11913/maxwh/glc_vjepa21/64x1_fix_frozen/checkpoints/checkpoint_epoch_00015.pyth
DST=$ROOT/runs/glc_vjepa21_64x1_fix/checkpoints/checkpoint_epoch_00015.pyth
echo "v64_watch2 start $(date)"
while kill -0 409015 2>/dev/null; do sleep 30; done
cd $ROOT/GLC_vjepa21
for S in val_kid val_exp val_chunk; do
  O=$R/v64_sampled/$S
  [ -e $O/DONE ] && continue
  echo "=== $S start $(date)"
  pids=()
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$ROOT/GLC_vjepa21 $ROOT/envs/glc/bin/python tools/glc_gazelle_paths.py \
      --cfg configs/Gazelle/VJEPA21_L_64x1_FIX.yaml --ckpt $SRC --out $O --split $S --frames sampled --shard $g/2 \
      >> $R/logs/v64_paths_${S}_$g.log 2>&1 &
    pids+=($!)
  done
  ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  if [ $ok = 1 ]; then date > $O/DONE; echo "=== $S done $(date)"; else echo "=== $S FAILED $(date)"; fi
done
mkdir -p $(dirname $DST); [ -e $DST ] || { cp $SRC $DST.part && mv $DST.part $DST && echo "checkpoint copied to $DST $(date)"; }
cp /scratch/11913/maxwh/glc_vjepa21/64x1_fix_frozen/stdout.log $ROOT/runs/dashboard/v64_stdout.log
echo "v64_watch2 end $(date); job 3724345 left running (node free for other work)"
