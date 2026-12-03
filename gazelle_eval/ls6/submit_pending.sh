#!/bin/bash
# Run on an LS6 LOGIN node (compute nodes may not call sbatch). Idempotent; safe to run any time:
#   1. gazeflow tasks: submits their CPU scoring job(s) to normal when the marker says SUBMIT PENDING/FAILED;
#      glc and rosetta tasks: scored by cpu_chain_ls6.sbatch (development queue); keeps 2 cpu-chain jobs while any is unscored
#   2. keeps 2 dev-chain jobs (running + queued) while tasks are open
#   bash submit_pending.sh            # once
#   bash submit_pending.sh --loop     # every 5 min until no task is open and nothing is left to submit
H=/work2/11913/maxwh/ls6/handoff
ROS=/work2/11913/maxwh/stampede3/rosetta_speech
ST=$H/dev_chain; mkdir -p $ST/done $ST/failed
export ENVS=${ENVS:-/work2/11913/maxwh/stampede3/envs}
A="-A CDA26011"
sub() { sbatch "$@" < /dev/null 2>&1 | grep -o 'Submitted batch job [0-9]*' | grep -o '[0-9]*$'; }
tasks() { grep -v '^\s*#' $H/dev_tasks.txt | awk 'NF'; }

once() {
  local open=0 waiting=0 unscored=0
  while read -r id type a1 a2; do
    if [ -e $ST/failed/$id ]; then continue; fi
    if [ ! -e $ST/done/$id ]; then open=$((open + 1)); continue; fi
    if [ $type = train ] || [ $type = paths ]; then
      grep -q SUBMIT $ST/done/$id && echo "trained (no scoring job)" > $ST/done/$id; continue
    fi
    if [ $type = glc ] || [ $type = rosetta ]; then   # scored by cpu_chain_ls6.sbatch
      { [ -e $ST/scored/$id ] || [ -e $ST/score_failed/$id ]; } || unscored=$((unscored + 1)); continue
    fi
    grep -qE "SUBMIT (PENDING|FAILED)|^\s*$" $ST/done/$id || continue
    case $type in
      gazeflow) j=$(STEPS=eval SPLIT=$a1 sub $A -p normal -t 08:00:00 $H/gazeflow_samples_ls6.sbatch) ;;
    esac
    if [ -n "${j// /}" ]; then echo "scoring: $j" > $ST/done/$id; echo "$(date '+%F %T') $id -> scoring job(s) $j"
    else waiting=$((waiting + 1)); echo "$(date '+%F %T') $id: scoring submit failed, will retry"; fi
  done < <(tasks)
  local chains; chains=$(squeue -u $USER -h -n dev-chain | wc -l)
  if [ $open -gt 0 ] && [ $chains -lt 2 ]; then
    for i in $(seq $chains 1); do echo "$(date '+%F %T') queued dev-chain $(sub $H/dev_chain2_ls6.sbatch)"; done
  fi
  local cpus; cpus=$(squeue -u $USER -h -n cpu-chain | wc -l)
  if [ $unscored -gt 0 ] && [ $cpus -lt 2 ]; then
    for i in $(seq $cpus 1); do echo "$(date '+%F %T') queued cpu-chain $(sub $H/cpu_chain_ls6.sbatch)"; done
  fi
  [ $open -gt 0 ] || [ $waiting -gt 0 ] || [ $unscored -gt 0 ] || [ $cpus -gt 0 ]
}

if [ "${1:-}" = --loop ]; then
  while once; do sleep 300; done; echo "$(date '+%F %T') all tasks done and scored-submitted; loop ends"
else once; fi
