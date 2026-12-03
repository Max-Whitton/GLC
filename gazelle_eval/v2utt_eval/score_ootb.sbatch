#!/bin/bash
# gaze_eval of the out-of-the-box baselines (ootb_paths.sbatch: glc_zeroshot com/peak/sample, gazeflow K=50) on one
# dataset_v2 val split, same protocol as score.sbatch (sets B and A). Run after score.sbatch for that split:
#   spatial of the baselines           -> scores/<split>/<set>/spatial_ootb.json  (center and v2utt are in spatial.json)
#   dynamics of all 10 path methods    -> scores/<split>/<set>/dynamics_all.json  (one call, so JSD bins are shared;
#                                         report_v2.py prefers it over dynamics.json)
#   tIoU sweep: glc_zeroshot_com, glc_zeroshot_peak, gazeflow (best-of-K over its 50 samples)
# Resumable unit by unit.  Lonestar6: SPLIT=val_kid sbatch -p development -t 02:00:00 -A CDA26011 score_ootb.sbatch
#SBATCH -J v2ootb-score
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A CDA26011
#SBATCH -o logs/%x-%j.out
set -uo pipefail
ROOT=/work2/11913/maxwh/stampede3
[ -d /opt/apps/python/3.12.11/lib ] && export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
PY=${PY:-$ROOT/envs/fixation/bin/python}
SPLIT=${SPLIT:?}; S=v2_$SPLIT
P=$ROOT/runs/v2utt_eval/paths; O=$ROOT/runs/v2utt_eval/scores${SUBSET:+_$SUBSET}/$SPLIT; mkdir -p $O/A $O/B
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
for m in v2utt v2utt_speech glc_zeroshot gazeflow; do [ -e $P/$m/$SPLIT/DONE ] || { echo "paths $m/$SPLIT not DONE"; exit 1; }; done
cd $ROOT/gaze_eval
GE="$PY -m gaze_eval ${SUBSET:+--ref-type $SUBSET}"   # SUBSET=noun|pronoun: those utterances only -> scores_<SUBSET>/
echo "score ootb $SPLIT on $(hostname) $(date)"
$GE flow --split $S || exit 1
NEW=(); for k in com peak sample; do NEW+=("glc_zeroshot_$k=$P/glc_zeroshot/$SPLIT/$k"); done; NEW+=("gazeflow=$P/gazeflow/$SPLIT")
M=(); for m in v2utt v2utt_speech; do for k in com peak sample; do M+=("${m}_$k=$P/$m/$SPLIT/$k"); done; done
for SET in B A; do
  SUB=(); [ $SET = A ] && SUB=(--subsample 8)
  [ -s $O/$SET/spatial_ootb.json ] || $GE spatial --split $S --pred "${NEW[@]}" --frames all "${SUB[@]}" --out $O/$SET/spatial_ootb.json
  [ -s $O/$SET/dynamics_all.json ] || $GE dynamics --split $S --pred "${M[@]}" "${NEW[@]}" "${SUB[@]}" --out $O/$SET/dynamics_all.json
done
for spec in glc_zeroshot_com=$P/glc_zeroshot/$SPLIT/com glc_zeroshot_peak=$P/glc_zeroshot/$SPLIT/peak gazeflow=$P/gazeflow/$SPLIT; do
  n=${spec%%=*}
  [ -s $O/fix_$n/result.json ] || $GE fixations --split $S --pred "$spec" --out $O/fix_$n 2>&1 | { grep --line-buffered -v "^INFO:pupil_labs" || true; }
done
echo "done $(date)"
