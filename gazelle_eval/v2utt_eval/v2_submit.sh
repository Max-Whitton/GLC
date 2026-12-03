#!/bin/bash
# Login-node driver for the whole dataset_v2 eval on LS6 (compute nodes cannot sbatch), 2026-12-02; replaces
# ootb_submit.sh. Keeps ootb_paths.sbatch (gpu-a100-dev) resubmitted until its 6 DONE exist, and submits the CPU
# scoring tasks below to `development` (3 submitted per user) when their inputs are ready, resubmitting each until its
# latest log ends in "done". Then report_v2.py for scores/ and scores_noun/.
#   nohup bash v2_submit.sh > logs/v2_submit.log 2>&1 &
# Task = job name prefix, script, SUBSET (- = all utterances), needs (a file that must exist first).
cd /work2/11913/maxwh/stampede3/runs/v2utt_eval
A="-A CDA26011"
log() { echo "$(TZ=America/New_York date '+%m-%d %H:%M') $*"; }
queued() { squeue -h -u maxwh -o "%j" | grep -qx "$1"; }
ndev() { squeue -h -u maxwh -p development -o %i | wc -l; }
done_job() { f=$(ls -t logs/$1-[0-9]*.out 2>/dev/null | head -1); [ -n "$f" ] && tail -1 "$f" | grep -q "^done"; }
ootb_ready() { [ -e paths/glc_zeroshot/$1/DONE ] && [ -e paths/gazeflow/$1/DONE ]; }
tasks() {  # name script subset needs
  for s in val_kid val_chunk val_exp; do echo "v2sc-$s score.sbatch - paths/v2utt_speech/$s/DONE"; done
  for s in val_kid val_chunk val_exp; do echo "v2scN-$s score.sbatch noun paths/v2utt_speech/$s/DONE"; done
  for s in val_kid val_chunk val_exp; do echo "v2ootb-$s score_ootb.sbatch - scores/$s/fix_v2utt_speech_peak/result.json"; done
  for s in val_kid val_chunk val_exp; do echo "v2ootbN-$s score_ootb.sbatch noun scores_noun/$s/fix_v2utt_speech_peak/result.json"; done
}
while :; do
  left=0
  n=$(ls paths/{glc_zeroshot,gazeflow}/*/DONE 2>/dev/null | wc -l)
  if [ $n -lt 6 ]; then
    left=1
    queued v2-ootb-paths || { log "ootb paths DONE $n/6: submit"; sbatch $A ootb_paths.sbatch | tail -1; }
  fi
  while read name script subset needs; do
    done_job $name && continue
    left=1
    queued $name && continue
    [ -e $needs ] || continue
    s=${name#*-}
    [[ $script == score_ootb.sbatch ]] && ! ootb_ready $s && continue
    [ $(ndev) -lt 3 ] || continue
    log "submit $name"
    if [ $subset = - ]; then SPLIT=$s sbatch -p development -t 02:00:00 $A -J $name $script | tail -1
    else SUBSET=$subset SPLIT=$s sbatch -p development -t 02:00:00 $A -J $name $script | tail -1; fi
  done < <(tasks)
  [ $left = 0 ] && break
  sleep 300
done
PY=/work2/11913/maxwh/stampede3/envs/fixation/bin/python
$PY report_v2.py scores > /dev/null && $PY report_v2.py scores_noun > /dev/null && log "all done: reports written"
