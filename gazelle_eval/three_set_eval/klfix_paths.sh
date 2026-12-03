#!/bin/bash
# On v572-234 (job 3724345, ends 12:26 pm CST Nov 19): sampled-frame paths (sets A, B) of the fixation-only KL run,
# all 3 splits on both GPUs -> runs/glc_paths_3sets/klfix_sampled/<split>/ + DONE; then copies its epoch-15
# checkpoint to /work2 (for tiled set-C paths on LS6 later).
export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
ROOT=/work2/11913/maxwh/stampede3; R=$ROOT/runs/glc_paths_3sets
CK=/scratch/11913/maxwh/glc_vjepa21/8x8_fix_klfix/checkpoints/checkpoint_epoch_00015.pyth
cd $ROOT/GLC_vjepa21
for S in val_kid val_exp val_chunk; do
  O=$R/klfix_sampled/$S; [ -e $O/DONE ] && continue
  echo "=== $S start $(date)"; pids=()
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$ROOT/GLC_vjepa21 $ROOT/envs/glc/bin/python tools/glc_gazelle_paths.py \
      --cfg configs/Gazelle/VJEPA21_L_8x8_FIX_KLFIX.yaml --ckpt $CK --out $O --split $S --frames sampled --shard $g/2 \
      >> $R/logs/klfix_paths_${S}_$g.log 2>&1 &
    pids+=($!)
  done
  ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  if [ $ok = 1 ]; then date > $O/DONE; echo "=== $S done $(date)"; else echo "=== $S FAILED $(date)"; fi
done
D=$ROOT/runs/glc_vjepa21_8x8_fix_klfix/checkpoints; mkdir -p $D
[ -e $D/checkpoint_epoch_00015.pyth ] || { cp $CK $D/.part && mv $D/.part $D/checkpoint_epoch_00015.pyth && echo "checkpoint copied $(date)"; }
echo "klfix_paths end $(date)"
