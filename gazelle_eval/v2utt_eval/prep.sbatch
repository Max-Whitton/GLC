#!/bin/bash
# Prediction-free part of score.sbatch, all three v2 splits: optic flow, gt summary, human fixation sweep.
# score.sbatch skips what this leaves done.
#SBATCH -J v2utt-prep
#SBATCH -p skx-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A CDA26011
#SBATCH -o logs/%x-%j.out
set -uo pipefail
ROOT=/work2/11913/maxwh/stampede3
[ -d /opt/apps/python/3.12.11/lib ] && export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
PY=$ROOT/envs/fixation/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd $ROOT/gaze_eval
for SPLIT in val_kid val_chunk val_exp; do
  O=$ROOT/runs/v2utt_eval/scores/$SPLIT; mkdir -p $O
  echo "=== $SPLIT $(date)"
  $PY -m gaze_eval flow --split v2_$SPLIT
  $PY -m gaze_eval gt --split v2_$SPLIT --out $O/gt_summary.json > /dev/null
done
for SPLIT in val_kid val_chunk val_exp; do
  O=$ROOT/runs/v2utt_eval/scores/$SPLIT
  [ -s $O/fix_human/result.json ] || $PY -m gaze_eval fixations --split v2_$SPLIT --pred human --out $O/fix_human 2>&1 | { grep --line-buffered -v "^INFO:pupil_labs" || true; }
done
echo "done $(date)"
