#!/bin/bash
# Full gaze_eval run on one CPU node: optic flow (cached, once per split) -> ground-truth summary ->
# fixation sweep + tIoU F1/AUC for each method -> dynamics of all methods in ONE call (comparable JSD) -> table.
#
#   METHODS="human gazeflow=/path/part_dir vjepa_com=/path/com" OUT=/path/results sbatch slurm/evaluate.sbatch
#
# Env vars:
#   METHODS   space-separated name=prediction_dir[,every=N] (part_*.npz, clip id -> (K, T, 2) reference px;
#             ,every=8 keeps every 8th frame and interpolates the rest); `human` = the
#             ground-truth gaze run through the detector (fixations only; skipped in the dynamics)
#   OUT       results folder (fixations/<name>/, dynamics.json, table.{csv,md}, gt_summary.json)
#   SPLIT     default val_kid
#   PY        python with numpy/scipy/pandas/cv2 + the fixation detector's deps (default: Stampede3's fixation env;
#             on Lonestar6 use /work2/11913/maxwh/ls6/envs/fixation/bin/python)
#   SWEEP     1 (default) = detector-setting sweep; 0 = Neon default setting only
#   EXTRA     extra args for every `fixations` call, e.g. "--tune-split val_chunk --tune-pred name=path"
#   GAZE_EVAL_CACHE  optic flow / frame-size cache (default gaze_eval/cache)
# Stampede3: -p spr -A CDA26011. Lonestar6: -p normal -A <alloc> (and PY as above).
#SBATCH -J gaze-eval
#SBATCH -p spr
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 24:00:00
#SBATCH -o %x-%j.out

set -euo pipefail
PKG=/work2/11913/maxwh/stampede3/gaze_eval
PY=${PY:-/work2/11913/maxwh/stampede3/envs/fixation/bin/python}
SPLIT=${SPLIT:-val_kid}
: "${METHODS:?set METHODS}" "${OUT:?set OUT}"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $PKG
mkdir -p "$OUT"
echo "split=$SPLIT methods=$METHODS out=$OUT cpus=${SLURM_CPUS_ON_NODE:-?} $(date)"

$PY -m gaze_eval flow --split $SPLIT
$PY -m gaze_eval gt --split $SPLIT --out "$OUT/gt_summary.json" > /dev/null

FIX=() DYN=()
for M in $METHODS; do
  NAME=${M%%=*}
  SW=(); [ "${SWEEP:-1}" = 0 ] && SW=(--no-sweep)
  $PY -m gaze_eval fixations --split $SPLIT --pred "$M" --out "$OUT/fixations/$NAME" "${SW[@]}" ${EXTRA:-} \
      2>&1 | { grep --line-buffered -v "^INFO:pupil_labs" || true; }
  FIX+=("$NAME=$OUT/fixations/$NAME")
  [ "$NAME" != human ] && DYN+=("$M")
done
if [ ${#DYN[@]} -gt 0 ]; then
  $PY -m gaze_eval dynamics --split $SPLIT --pred "${DYN[@]}" --out "$OUT/dynamics.json"
  $PY -m gaze_eval report --dynamics "$OUT/dynamics.json" --fixations "${FIX[@]}" --out "$OUT/table"
else
  $PY -m gaze_eval report --fixations "${FIX[@]}" --out "$OUT/table"
fi
echo "done $(date)"
