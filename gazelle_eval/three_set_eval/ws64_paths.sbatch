#!/bin/bash
# Three-set eval paths (dataset v1) for wsashawn's GLC run 3632878, epoch 13 (user request 2026-12-06).
# His checkpoint is our v64 model (frozen V-JEPA 2.1 ViT-L, 64x1, 256 px; config identical apart from paths,
# batch sizes and his fixation head: `fixation_head` 96 -> 1 instead of our `fix_head` 1536 -> 1). Gaze paths use
# only the heatmap, so the fixation head is switched off (FIX_HEAD.ENABLE False) and its 2 checkpoint keys are
# the only allowed mismatch (checked below). 64x1 predicts every frame: FRAMES=sampled serves sets A, B and C,
# as for v64. Output: runs/glc_paths_3sets/ws64_sampled/<split>/{com,peak,sample,DONE}; then score3 scores it.
#   sbatch ws64_paths.sbatch
#SBATCH -J ws64-paths
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A CDA26011
#SBATCH -o /work2/11913/maxwh/stampede3/runs/glc_paths_3sets/logs/%x-%j.out
export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
ROOT=/work2/11913/maxwh/stampede3; R=$ROOT/runs/glc_paths_3sets
CKPT=$ROOT/runs/wsashawn_3632878/checkpoints/checkpoint_epoch_00013.pyth
NG=$(nvidia-smi -L | wc -l)
echo "ws64 paths on $(hostname), $NG GPUs, $(date)"
cd $ROOT/GLC_vjepa21
for S in val_kid val_exp val_chunk; do
  O=$R/ws64_sampled/$S
  [ -e $O/DONE ] && continue
  echo "=== $S start $(date)"
  pids=()
  for g in $(seq 0 $((NG - 1))); do
    L=$R/logs/ws64_paths_${S}_$g.log
    CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$ROOT/GLC_vjepa21 $ROOT/envs/glc/bin/python tools/glc_gazelle_paths.py \
      --cfg configs/Gazelle/VJEPA21_L_64x1_FIX.yaml --ckpt $CKPT --out $O --split $S --frames sampled \
      --shard $g/$NG --allow-mismatch FIX_HEAD.ENABLE False >> $L 2>&1 &
    pids+=($!)
  done
  ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  # the only allowed mismatch: his fixation head (0 missing, 2 unexpected fixation_head.*)
  for g in $(seq 0 $((NG - 1))); do
    grep -h 'checkpoint/model mismatch' $R/logs/ws64_paths_${S}_$g.log | grep -v "0 missing \[\], 2 unexpected \['fixation_head.bias', 'fixation_head.weight'\]" && { echo "unexpected key mismatch: stop"; ok=0; }
  done
  if [ $ok = 1 ]; then date > $O/DONE; echo "=== $S done $(date)"; else echo "=== $S FAILED $(date)"; exit 1; fi
done
echo "ws64 paths end $(date)"
