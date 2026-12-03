#!/bin/bash
# gaze_eval of the two dataset_v2 runs (v2utt, v2utt_speech) on one v2 val split, CPU node. Protocol as
# runs/glc_paths_3sets/score3.sbatch, on utterance clips (gaze_eval split v2_<split>):
#   B  every frame scored; models predict their sampled frames 0, 8, 16, ... of the clip, linearly interpolated
#   A  frames 0, 8, 16, ... only (spatial --subsample 8, dynamics --subsample 8); tIoU of A = B for these models
#   spatial on every fixation=1 frame with valid gaze; dynamics of all paths in one call per set (shared JSD bins);
#   tIoU: detector sweep for human, and each model's com and peak paths
# Resumable unit by unit (each output file / fix_<name>/result.json is skipped when present); needs the paths DONE.
#   Stampede3: SPLIT=val_kid sbatch score.sbatch      -> runs/v2utt_eval/scores/<split>/
#   Lonestar6: SPLIT=val_kid PY=/work2/11913/maxwh/ls6/envs/fixation/bin/python sbatch -p normal -A <ls6 alloc> score.sbatch
#              (development: add -t 02:00:00 and resubmit until "done")
#SBATCH -J v2utt-score
#SBATCH -p spr
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 10:00:00
#SBATCH -A CDA26011
#SBATCH -o logs/%x-%j.out
set -uo pipefail
ROOT=/work2/11913/maxwh/stampede3
[ -d /opt/apps/python/3.12.11/lib ] && export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
PY=${PY:-$ROOT/envs/fixation/bin/python}
SPLIT=${SPLIT:?}; S=v2_$SPLIT
P=$ROOT/runs/v2utt_eval/paths; O=$ROOT/runs/v2utt_eval/scores${SUBSET:+_$SUBSET}/$SPLIT; mkdir -p $O/A $O/B
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
for m in v2utt v2utt_speech; do [ -e $P/$m/$SPLIT/DONE ] || { echo "paths $m/$SPLIT not DONE"; exit 1; }; done
cd $ROOT/gaze_eval
GE="$PY -m gaze_eval ${SUBSET:+--ref-type $SUBSET}"   # SUBSET=noun|pronoun: those utterances only -> scores_<SUBSET>/
echo "score $SPLIT on $(hostname) $(date)"
$GE flow --split $S || exit 1
[ -s $O/gt_summary.json ] || $GE gt --split $S --out $O/gt_summary.json > /dev/null
M=(); for m in v2utt v2utt_speech; do for k in com peak sample; do M+=("${m}_$k=$P/$m/$SPLIT/$k"); done; done
for SET in B A; do
  SUB=(); [ $SET = A ] && SUB=(--subsample 8)
  [ -s $O/$SET/spatial.json ] || $GE spatial --split $S --pred "${M[@]}" center --frames all "${SUB[@]}" --out $O/$SET/spatial.json
  [ -s $O/$SET/dynamics.json ] || $GE dynamics --split $S --pred "${M[@]}" "${SUB[@]}" --out $O/$SET/dynamics.json
done
for spec in human v2utt_com=$P/v2utt/$SPLIT/com v2utt_peak=$P/v2utt/$SPLIT/peak \
            v2utt_speech_com=$P/v2utt_speech/$SPLIT/com v2utt_speech_peak=$P/v2utt_speech/$SPLIT/peak; do
  n=${spec%%=*}
  [ -s $O/fix_$n/result.json ] || $GE fixations --split $S --pred "$spec" --out $O/fix_$n 2>&1 | { grep --line-buffered -v "^INFO:pupil_labs" || true; }
done
echo "done $(date)"
