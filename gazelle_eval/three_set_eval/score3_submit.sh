#!/bin/bash
# Submit score3.sbatch for every (split, set) that has work it can do now and is not queued or finished.
# Run on a login node of either cluster:
#   bash score3_submit.sh                        # Stampede3, partition spr (default)
#   P=development T=02:00:00 bash score3_submit.sh   # LS6 CPU dev queue (resumes unit by unit)
#   bash score3_submit.sh --loop                 # every 10 min until all nine are finished
#   bash score3_submit.sh --status               # print what is ready / done, submit nothing
R=/work2/11913/maxwh/stampede3/runs/glc_paths_3sets
P=${P:-spr}; T=${T:-12:00:00}; A=${A:-CDA26011}
MODELS="vjepaL unfrozen speech v64 klfix ftenc ws64 face ws8"
mkdir -p $R/logs $R/scores/claims
# Cross-cluster claims (squeue cannot see the other cluster): scores/claims/<split>-<set> = "<cluster> <jobid> <epoch>".
# A (split, set) claimed by the OTHER cluster within the last 24 h is skipped; delete the file to release it.
CL=$(hostname | grep -q ls6 && echo ls6 || echo stampede3)
claimed_elsewhere() { local f=$R/scores/claims/$1-$2 c j t; [ -e $f ] || return 1; read -r c j t < $f
  [ "$c" != $CL ] && [ $(( $(date +%s) - ${t:-0} )) -lt 86400 ] && echo "$c $j"; }
src() { if [ $2 = C ] && [ $1 != v64 ] && [ $1 != ws64 ]; then echo tiled; else echo sampled; fi; }
fixes() { case $1 in A) echo "v64:sampled_every8 ws64:sampled_every8";; B) echo "vjepaL:sampled unfrozen:sampled speech:sampled v64:sampled klfix:sampled ftenc:sampled ws64:sampled face:sampled ws8:sampled";;
          C) echo "vjepaL:tiled unfrozen:tiled speech:tiled klfix:tiled ftenc:tiled face:tiled ws8:tiled";; esac; }

once() {
  local left=0
  for S in val_kid val_exp val_chunk; do for X in A B C; do
    local todo=0 can=0 all=1 m mf f k
    for m in $MODELS; do [ -e $R/${m}_$(src $m $X)/$S/DONE ] || all=0; done
    for J in spatial dynamics; do   # missing, or lacking a model added later
      for m in $MODELS; do grep -q "\"${m}_com\"" $R/scores/$S/$X/$J.json 2>/dev/null || { todo=1; [ $all = 1 ] && can=1; }; done
    done
    for mf in $(fixes $X); do m=${mf%%:*}; f=${mf#*:}
      for k in com peak; do [ -s $R/scores/$S/fix_${m}_${f}_$k/result.json ] && continue
        todo=1; [ -e $R/${m}_${f%_every8}/$S/DONE ] && can=1; done
    done
    [ $todo = 1 ] && left=$((left + 1))
    local q; q=$(squeue -u $USER -h -n score3-$S-$X -o %i | head -1)
    local other; other=$(claimed_elsewhere $S $X) && [ -z "$q" ] && q="on $other"
    printf "%-9s %s  %s\n" $S $X "$([ $todo = 0 ] && echo finished || { [ -n "$q" ] && echo "queued/running $q" || { [ $can = 1 ] && echo ready || echo "waiting for paths"; }; })"
    if [ "${1:-}" != --status ] && [ $todo = 1 ] && [ $can = 1 ] && [ -z "$q" ]; then
      j=$(SPLIT=$S SET=$X sbatch -J score3-$S-$X -p $P -t $T -A $A $R/score3.sbatch 2>/dev/null | grep -o 'Submitted batch job [0-9]*' | grep -o '[0-9]*$')
      [ -n "$j" ] && echo "$CL $j $(date +%s)" > $R/scores/claims/$S-$X
      echo "    submitted ${j:-FAILED}"
    fi
  done; done
  [ $left -gt 0 ]
}
if [ "${1:-}" = --loop ]; then while once; do sleep 600; done; echo "all nine finished; python $R/report3.py"
else once "${1:-}"; fi
