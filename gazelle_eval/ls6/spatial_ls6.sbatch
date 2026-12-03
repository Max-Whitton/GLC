#!/bin/bash
# GazeFlow spatial metrics (gaze_eval spatial: AUC-Judd, adaptive F1 / P / R, AAE on GazeFlow's 8 frames per clip,
# fixation=1 frames only) of every model on each split -> runs/gaze_eval_<split>/spatial.json.
# Methods: the four GLC models' sampled-frames paths (com, peak, sample), GazeFlow where its samples exist on
# /work2 (runs/gazeflow_gazelle/<split>), and the center bias. ~minutes per split on one node.
#   sbatch spatial_ls6.sbatch                     # all three splits
#   SPLITS="val_kid" sbatch spatial_ls6.sbatch
#SBATCH -J spatial
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -A CDA26011
#SBATCH -o /work2/11913/maxwh/ls6/handoff/logs/%x-%j.out
set -uo pipefail
ROOT=/work2/11913/maxwh/stampede3
R=$ROOT/runs
PY=${PY:-$ROOT/envs/fixation/bin/python}
cd $ROOT/gaze_eval
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
fail=0
for S in ${SPLITS:-val_kid val_exp val_chunk}; do
  P=()
  for m in vjepa:glc_paths_vjepa_8x8fix_ls6_sampled fixhead2:glc_paths_fixhead2_ls6_sampled \
           zeroshot:glc_paths_zeroshot_ls6_sampled ft64:glc_paths_ft64_ls6_sampled; do
    for k in com peak sample; do
      d=$R/${m#*:}/$S/$k
      if ls $d/*.npz > /dev/null 2>&1; then P+=("${m%%:*}_$k=$d"); else echo "missing: $d"; fi
    done
  done
  if ls $R/gazeflow_gazelle/$S/*.npz > /dev/null 2>&1; then P+=("gazeflow=$R/gazeflow_gazelle/$S"); else echo "no GazeFlow samples for $S"; fi
  P+=(center)
  echo "=== $S: ${#P[@]} methods $(date)"
  $PY -m gaze_eval spatial --split $S --pred "${P[@]}" --out $R/gaze_eval_$S/spatial.json || fail=1
done
echo "done $(date)"
exit $fail
