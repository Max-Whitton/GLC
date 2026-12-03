#!/bin/bash
# Works through dev_tasks.txt on gpu-a100-dev (the only LS6 GPU queue that starts within hours, 2026-11-11; it
# allows 1 running / 3 submitted jobs per user and 2 h per job). Each job first queues its own successor
# (afterany), then runs the pending tasks in order until the time limit; the successor resumes the task that was
# cut off (all task types resume). After a task finishes, its CPU scoring job goes to the normal queue:
#   glc      -> STEPS=eval glc_paths_ls6.sbatch            (gaze_eval dynamics + fixation sweeps)
#   gazeflow -> STEPS=eval gazeflow_samples_ls6.sbatch
#   rosetta  -> rosetta_speech/align_ls6.sbatch for TEXT=full, ref, object
# A task that exits with an error is marked failed and skipped; the chain stops when no task is pending.
#   sbatch dev_chain_ls6.sbatch      # start (or restart) the chain; add lines to dev_tasks.txt any time
#SBATCH -J dev-chain
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A CDA26011
#SBATCH --requeue
#SBATCH -o /work2/11913/maxwh/ls6/handoff/logs/%x-%j.out
set -uo pipefail
H=/work2/11913/maxwh/ls6/handoff
ROS=/work2/11913/maxwh/stampede3/rosetta_speech
ST=$H/dev_chain; mkdir -p $ST/done $ST/failed $ST/successor
export ENVS=${ENVS:-/work2/11913/maxwh/stampede3/envs}   # the Stampede3 venvs run on LS6 as they are
TASKS=$H/dev_tasks.txt
A="-A CDA26011"

tasks() { grep -v '^\s*#' $TASKS | awk 'NF'; }
is_open() { [ ! -e $ST/done/$1 ] && [ ! -e $ST/failed/$1 ]; }
n_open() { local n=0; while read -r id _; do is_open $id && n=$((n + 1)); done < <(tasks); echo $n; }
sub() { sbatch "$@" < /dev/null 2>&1 | grep -o 'Submitted batch job [0-9]*' | grep -o '[0-9]*$'; }

echo "dev-chain $SLURM_JOB_ID on $(hostname), $(n_open) open tasks, $(date)"
[ "$(n_open)" -gt 0 ] || { echo "nothing to do"; exit 0; }
if [ -s $ST/successor/$SLURM_JOB_ID ]; then NEXT=$(cat $ST/successor/$SLURM_JOB_ID)   # requeued after a node failure
else NEXT=$(sub $A -d afterany:$SLURM_JOB_ID $H/dev_chain_ls6.sbatch); echo "$NEXT" > $ST/successor/$SLURM_JOB_ID; fi
echo "successor: ${NEXT:-SUBMIT FAILED}"

while read -r id type a1 a2; do
  is_open $id || continue
  echo "=== $id ($type $a1 ${a2:-}) start $(date)"
  case $type in
    glc)      (cd $H && STEPS=paths MODEL=$a1 SPLIT=$a2 bash glc_paths_ls6.sbatch < /dev/null) ;;
    gazeflow) (cd $H && STEPS=samples SPLIT=$a1 bash gazeflow_samples_ls6.sbatch < /dev/null) ;;
    rosetta)  (cd $ROS && bash embed_ls6.sbatch < /dev/null) ;;
    *) echo "unknown task type $type"; false ;;
  esac
  rc=$?
  if [ $rc != 0 ]; then echo "=== $id FAILED (exit $rc) $(date)"; echo $rc > $ST/failed/$id; continue; fi
  case $type in
    glc)      j=$(STEPS=eval MODEL=$a1 SPLIT=$a2 sub $A -p normal -t 03:00:00 $H/glc_paths_ls6.sbatch) ;;
    gazeflow) j=$(STEPS=eval SPLIT=$a1 sub $A -p normal -t 08:00:00 $H/gazeflow_samples_ls6.sbatch) ;;
    rosetta)  j=$(for t in full ref object; do TEXT=$t sub $ROS/align_ls6.sbatch; done | tr '\n' ' ') ;;
  esac
  echo "${j:-SUBMIT FAILED}" > $ST/done/$id
  echo "=== $id done $(date); scoring job(s): ${j:-SUBMIT FAILED}"
done < <(tasks)

if [ "$(n_open)" = 0 ] && [ -n "${NEXT:-}" ]; then scancel $NEXT; echo "all tasks done; cancelled successor $NEXT"; fi
echo "dev-chain $SLURM_JOB_ID end $(date)"
