#!/bin/bash
# (v2: LS6 rejects sbatch from compute nodes, so this job submits nothing; submit_pending.sh on a login node
#  keeps the next chain job queued and submits the scoring jobs of finished tasks.)
# Works through dev_tasks.txt on gpu-a100-dev (the only LS6 GPU queue that starts within hours, 2026-11-11; it
# allows 1 running / 3 submitted jobs per user and 2 h per job). Each job first queues its own successor
# (afterany), then runs the pending tasks in order until the time limit; the successor resumes the task that was
# cut off (all task types resume). After a task finishes, its CPU scoring job goes to the normal queue:
#   glc      -> STEPS=eval glc_paths_ls6.sbatch            (gaze_eval dynamics + fixation sweeps)
#   gazeflow -> STEPS=eval gazeflow_samples_ls6.sbatch
#   rosetta  -> rosetta_speech/align_ls6.sbatch for TEXT=full, ref, object
# A task that exits with an error is marked failed and skipped; the chain stops when no task is pending.
#   sbatch dev_chain2_ls6.sbatch     # start (or restart) the chain; add lines to dev_tasks.txt any time
# Task types: glc MODEL SPLIT | rosetta | gazeflow SPLIT | train <name> (train_tasks/<name>.env)
#             | paths MODEL SPLIT FRAMES (three-set eval paths only; scored by runs/glc_paths_3sets/score3.sbatch)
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

tasks() { grep -v '^\s*#' $TASKS | awk 'NF'; }
is_open() { [ ! -e $ST/done/$1 ] && [ ! -e $ST/failed/$1 ]; }
n_open() { local n=0; while read -r id _; do is_open $id && n=$((n + 1)); done < <(tasks); echo $n; }

echo "dev-chain $SLURM_JOB_ID on $(hostname), $(n_open) open tasks, $(date)"
[ "$(n_open)" -gt 0 ] || { echo "nothing to do"; exit 0; }

while read -r id type a1 a2 a3; do
  is_open $id || continue
  echo "=== $id ($type $a1 ${a2:-}) start $(date)"
  case $type in
    glc)      (cd $H && STEPS=paths MODEL=$a1 SPLIT=$a2 bash glc_paths_ls6.sbatch < /dev/null) ;;
    paths)    (cd $H && STEPS=paths MODEL=$a1 SPLIT=$a2 FRAMES=${a3:-sampled} bash glc_paths_ls6.sbatch < /dev/null) ;;
    gazeflow) (cd $H && STEPS=samples SPLIT=$a1 bash gazeflow_samples_ls6.sbatch < /dev/null) ;;
    rosetta)  (cd $ROS && bash embed_ls6.sbatch < /dev/null) ;;
    train)    # train_tasks/<a1>.env sets CODE/CFG/NAME/GPUS and REQUIRES; resumes from the last epoch checkpoint
              (source $H/train_tasks/$a1.env; [ -e "${REQUIRES:-/}" ] || { echo "not ready: $REQUIRES"; exit 99; }
               cd $H && bash train_ls6.sbatch < /dev/null) ;;
    *) echo "unknown task type $type"; false ;;
  esac
  rc=$?
  if [ $rc = 99 ]; then echo "=== $id skipped (prerequisite missing) $(date)"; continue; fi
  if [ $rc != 0 ]; then echo "=== $id FAILED (exit $rc) $(date)"; echo $rc > $ST/failed/$id; continue; fi
  echo "SUBMIT PENDING" > $ST/done/$id   # submit_pending.sh submits the scoring job(s)
  echo "=== $id done $(date)"
done < <(tasks)

echo "dev-chain $SLURM_JOB_ID end $(date)"
