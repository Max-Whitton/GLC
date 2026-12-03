#!/bin/bash
# Login-node driver for the dataset_v2 out-of-the-box baselines (LS6 compute nodes cannot sbatch), 2026-12-02:
# resubmits ootb_paths.sbatch until all 6 DONE exist, then score_ootb.sbatch per split (development: 3 submitted
# per user, so it waits for room) until each log ends in "done", then report_v2.py.
#   nohup bash ootb_submit.sh > logs/ootb_submit.log 2>&1 &
cd /work2/11913/maxwh/stampede3/runs/v2utt_eval
P=paths; A="-A CDA26011"
q() { squeue -h -u maxwh -o "%j" | grep -c "^$1"; }
ndev() { squeue -h -u maxwh -p development -o %i | wc -l; }
log() { echo "$(TZ=America/New_York date '+%m-%d %H:%M') $*"; }
splits="val_kid val_chunk val_exp"
while :; do
  n=$(ls $P/{glc_zeroshot,gazeflow}/*/DONE 2>/dev/null | wc -l)
  [ $n -ge 6 ] && break
  if [ $(q v2-ootb-paths) = 0 ]; then log "paths DONE $n/6: resubmit"; sbatch $A ootb_paths.sbatch | tail -1; fi
  sleep 300
done
log "paths all DONE"
while :; do
  left=0
  for s in $splits; do
    f=$(ls -t logs/v2ootb-$s-*.out 2>/dev/null | head -1)
    [ -n "$f" ] && tail -1 "$f" | grep -q "^done" && continue
    left=1
    [ $(q v2ootb-$s) = 0 ] || continue
    if [ ! -e scores/$s/fix_v2utt_speech_peak/result.json ]; then   # score.sbatch first (shared flow cache)
      if [ $(q v2sc-$s) = 0 ] && [ $(ndev) -lt 3 ]; then
        log "resubmit v2utt score $s"; SPLIT=$s sbatch -p development -t 02:00:00 $A -J v2sc-$s score.sbatch | tail -1
      fi
      continue
    fi
    [ $(ndev) -lt 3 ] || continue
    log "submit score $s"; SPLIT=$s sbatch $A -J v2ootb-$s score_ootb.sbatch | tail -1
  done
  [ $left = 0 ] && break
  sleep 300
done
log "scoring done"; /work2/11913/maxwh/stampede3/envs/fixation/bin/python report_v2.py > /dev/null && log "report written"
