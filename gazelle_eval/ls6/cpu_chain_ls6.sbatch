#!/bin/bash
# CPU scoring (gaze_eval, STEPS=eval of glc_paths_ls6.sbatch) of finished GLC dev-chain tasks, one after another,
# on the CPU development queue (2026-11-11: normal was ~2 days out; development allows 1 running / 3 submitted
# jobs per user, 2 h each). A task (dynamics + two fixation sweeps, ~50 min) only starts if >= 65 min remain;
# one cut off by the time limit is rerun from the start by the next job. submit_pending.sh keeps these queued.
# Rosetta alignment (rosetta_speech/align_parallel_ls6.sh, ~1-1.5 h, not resumable) goes first, once
# rosetta-embed is done, and only at the start of a job (needs 110 min left).
# Markers: dev_chain/scored/<id> (done), dev_chain/score_failed/<id> (exit code; delete to retry).
#SBATCH -J cpu-chain
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A CDA26011
#SBATCH --requeue
#SBATCH -o /work2/11913/maxwh/ls6/handoff/logs/%x-%j.out
set -uo pipefail
H=/work2/11913/maxwh/ls6/handoff
ST=$H/dev_chain; mkdir -p $ST/scored $ST/score_failed
export ENVS=${ENVS:-/work2/11913/maxwh/stampede3/envs}
T0=$(date +%s); NEED=$((65 * 60)); LIMIT=$((120 * 60))
echo "cpu-chain $SLURM_JOB_ID on $(hostname) $(date)"
R=rosetta-embed
if [ -e $ST/done/$R ] && [ ! -e $ST/scored/$R ] && [ ! -e $ST/score_failed/$R ] && [ $(( LIMIT - ($(date +%s) - T0) )) -ge $((110 * 60)) ]; then
  echo "=== rosetta align start $(date)"
  (cd /work2/11913/maxwh/stampede3/rosetta_speech && bash align_parallel_ls6.sh < /dev/null); rc=$?
  if [ $rc = 0 ]; then
    date > $ST/scored/$R; echo "=== rosetta align done $(date)"
    # speech inputs for GLC (ref captions, ortho_all map), then queue the speech training run on the GPU chain
    SPD=/work2/11913/maxwh/stampede3/gazelle/speech_ortho_ref
    (cd /work2/11913/maxwh/stampede3/rosetta_speech && /work2/11913/maxwh/stampede3/envs/glc/bin/python speech_for_glc.py \
        --text ref --method ortho_all --out $SPD < /dev/null) && [ -e $SPD/READY ] && \
      { grep -q "^train-speech-ortho-ref " $H/dev_tasks.txt || echo "train-speech-ortho-ref   train speech_ortho_ref" >> $H/dev_tasks.txt; \
        echo "=== speech inputs ready; queued train-speech-ortho-ref $(date)"; } || echo "=== speech_for_glc FAILED $(date)"
  else echo $rc > $ST/score_failed/$R; echo "=== rosetta align FAILED (exit $rc) $(date)"; fi
fi
while read -r id type a1 a2; do
  [ "$type" = glc ] && [ -e $ST/done/$id ] || continue
  { [ -e $ST/scored/$id ] || [ -e $ST/score_failed/$id ]; } && continue
  left=$((LIMIT - ($(date +%s) - T0)))
  [ $left -ge $NEED ] || { echo "only $((left / 60)) min left; stopping before $id"; break; }
  echo "=== score $id ($a1 $a2) start $(date)"
  (cd $H && STEPS=eval MODEL=$a1 SPLIT=$a2 bash glc_paths_ls6.sbatch < /dev/null); rc=$?
  if [ $rc = 0 ]; then date > $ST/scored/$id; echo "=== score $id done $(date)"
  else echo $rc > $ST/score_failed/$id; echo "=== score $id FAILED (exit $rc) $(date)"; fi
done < <(grep -v '^\s*#' $H/dev_tasks.txt | awk 'NF')
echo "cpu-chain $SLURM_JOB_ID end $(date)"
