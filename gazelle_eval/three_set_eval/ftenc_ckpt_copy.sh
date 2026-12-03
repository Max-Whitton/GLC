#!/bin/bash
# Stampede3 login node: wait for training job 3785211 (fine-tuned encoder) to end, then copy its epoch-15 checkpoint
# from Stampede3 scratch to /work2, where LS6 can read it (LS6's ftenc_watch.sh starts the eval from there).
SRC=/scratch/11913/maxwh/glc_vjepa21/8x8_fix_ftenc/checkpoints/checkpoint_epoch_00015.pyth
D=/work2/11913/maxwh/stampede3/runs/glc_vjepa21_8x8_fix_ftenc/checkpoints
echo "ftenc_ckpt_copy start $(date)"
while squeue -h -j 3785211 2>/dev/null | grep -q .; do sleep 120; done
echo "training job ended $(date)"
[ -s $SRC ] || { echo "no epoch-15 checkpoint at $SRC: training did not finish"; exit 1; }
mkdir -p $D && cp $SRC $D/.part && mv $D/.part $D/checkpoint_epoch_00015.pyth && echo "copied $(date): $(ls -la $D/checkpoint_epoch_00015.pyth)"
