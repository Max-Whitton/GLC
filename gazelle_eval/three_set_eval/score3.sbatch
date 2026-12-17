#!/bin/bash
# 2026-12-06: ws64 = wsashawn run 3632878 epoch 13 (a v64 replica; paths from ws64_paths.sbatch), handled like v64.
# 2026-12-15: ws8 = wsashawn run 3664758 epoch 15 (frozen ViT-L 8x8 like vjepaL, his fixation head dropped), handled like face.
# Three-set gaze-path eval (user request 2026-11-18) of the frozen ViT-L 8x8 (vjepaL), unfrozen 8x8 (unfrozen),
# 8x8 + parent speech (speech) and 64x1 (v64) V-JEPA GLC models, one split and one set per job, on a CPU node:
#   A  every model reduced to frames 0, 8, 16, ...; spatial and dynamics scored on those frames only
#      (both ground truth and predictions; dynamics steps are 8-frame steps); tIoU: each path reduced to frames
#      0, 8, 16, ... and linearly interpolated to 30 Hz (gaze_eval --every 8), scored at 30 Hz (user choice)
#   B  every frame scored; 64x1 predicts every frame, the 8x8 models predict frames 0, 8, 16, ... and are
#      linearly interpolated in between (paths from FRAMES=sampled)
#   C  every frame scored and every model predicts every frame (8x8 models: FRAMES=tiled windows)
# Spatial metrics on every fixation=1 frame with valid gaze (A: those at frames 0, 8, 16, ...), not GazeFlow's
# 8 frames per clip. Dynamics: one call per set (JSD bins span the methods of the call). tIoU: fixation sweep per
# model and path (com, peak) as in glc_paths_ls6.sbatch. A-set tIoU of 8x8 models equals B (their paths are
# already 0, 8, 16, ... + interpolation) and C-set tIoU of v64 equals B, so those are not recomputed (report3.py
# fills them in).
# Inputs: runs/glc_paths_3sets/<model>_<sampled|tiled>/<split>/{com,peak,sample} with a DONE marker
# (glc_paths_ls6.sbatch). Units whose paths are not DONE are skipped; finished units are skipped, so resubmitting
# resumes. Outputs: runs/glc_paths_3sets/scores/<split>/<set>/{spatial.json,dynamics.json} and
# scores/<split>/fix_<model>_<src>_<path>/ (src: sampled, sampled_every8, tiled).
#   SPLIT=val_kid SET=B sbatch -p spr -A CDA26011 score3.sbatch          (Stampede3)
#   SPLIT=val_kid SET=B sbatch -p development -A CDA26011 score3.sbatch  (LS6; 2 h, resumes per unit)
#   score3_submit.sh submits every (split, set) whose paths are ready.
#SBATCH -J score3
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o /work2/11913/maxwh/stampede3/runs/glc_paths_3sets/logs/%x-%j.out
set -uo pipefail
ROOT=/work2/11913/maxwh/stampede3
R=${R3:-$ROOT/runs/glc_paths_3sets}   # R3: another root, for tests
SPLIT=${SPLIT:?set SPLIT}; SET=${SET:?set SET=A, B or C}
[ -d /opt/apps/python/3.12.11/lib ] && export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}  # Stampede3
PY=${PY:-$ROOT/envs/fixation/bin/python}
GE="$PY -m gaze_eval ${MAX_CLIPS:+--max-clips $MAX_CLIPS}"   # MAX_CLIPS: smoke tests (and no detector sweep)
O=$R/scores/$SPLIT; mkdir -p $O/$SET
cd $ROOT/gaze_eval
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
MODELS="vjepaL unfrozen speech v64 klfix ftenc ws64 face ws8"
src() { if [ $SET = C ] && [ $1 != v64 ] && [ $1 != ws64 ]; then echo tiled; else echo sampled; fi; }   # paths folder per model
ready() { [ -e $R/${1}_$(src $1)/$SPLIT/DONE ]; }
echo "score3 SPLIT=$SPLIT SET=$SET on $(hostname) $(date)"
fail=0

# spatial and dynamics: all models in one call each, only once every model's paths are ready
P=(); notready=""
for m in $MODELS; do
  ready $m || { notready="$notready $m"; continue; }
  for k in com peak sample; do P+=("${m}_$k=$R/${m}_$(src $m)/$SPLIT/$k"); done
done
SUB=(); SP=(--frames all); [ $SET = A ] && { SUB=(--subsample 8); SP=(--frames all --subsample 8); }
if [ -n "$notready" ]; then echo "spatial/dynamics wait for:$notready"
else
  # models missing from an existing result (a model added later, e.g. klfix on 2026-11-19)
  lacks() { local m miss=""; for m in $MODELS; do grep -q "\"${m}_com\"" $1 2>/dev/null || miss="$miss $m"; done; echo $miss; }
  SPM=$(lacks $O/$SET/spatial.json)
  if [ ! -s $O/$SET/spatial.json ]; then
    echo "=== spatial start $(date)"
    $GE spatial --split $SPLIT --pred "${P[@]}" center "${SP[@]}" --out $O/$SET/spatial.json.part \
      && mv $O/$SET/spatial.json.part $O/$SET/spatial.json || { echo "spatial FAILED"; fail=1; }
  elif [ -n "$SPM" ]; then   # spatial scores each method on its own: score only the new models, merge
    echo "=== spatial (add:$SPM) start $(date)"
    PA=(); for m in $SPM; do for k in com peak sample; do PA+=("${m}_$k=$R/${m}_$(src $m)/$SPLIT/$k"); done; done
    $GE spatial --split $SPLIT --pred "${PA[@]}" "${SP[@]}" --out $O/$SET/spatial.add.json.part \
      && $PY -c "import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); a['methods'].update(b['methods']); json.dump(a, open(sys.argv[3], 'w'), indent=1)" \
           $O/$SET/spatial.json $O/$SET/spatial.add.json.part $O/$SET/spatial.json.merged \
      && cp -n $O/$SET/spatial.json $O/$SET/spatial.json.bak_4models && mv $O/$SET/spatial.json.merged $O/$SET/spatial.json \
      && rm $O/$SET/spatial.add.json.part || { echo "spatial add FAILED"; fail=1; }
  fi
  if [ -n "$(lacks $O/$SET/dynamics.json)" ]; then   # JSD bins span the methods of one call: rerun all models
    [ -s $O/$SET/dynamics.json ] && mv $O/$SET/dynamics.json $O/$SET/dynamics.json.bak_$(date +%Y%m%d_%H%M%S)
    echo "=== dynamics start $(date)"
    $GE dynamics --split $SPLIT --pred "${P[@]}" "${SUB[@]}" --out $O/$SET/dynamics.json.part \
      && mv $O/$SET/dynamics.json.part $O/$SET/dynamics.json || { echo "dynamics FAILED"; fail=1; }
  fi
fi

# tIoU fixation sweeps (com, peak) that this set needs and no other set already computes
case $SET in
  A) FIX="v64:sampled_every8 ws64:sampled_every8" ;;
  B) FIX="vjepaL:sampled unfrozen:sampled speech:sampled v64:sampled klfix:sampled ftenc:sampled ws64:sampled face:sampled ws8:sampled" ;;
  C) FIX="vjepaL:tiled unfrozen:tiled speech:tiled klfix:tiled ftenc:tiled face:tiled ws8:tiled" ;;
esac
$GE flow --split $SPLIT > /dev/null   # no-op once cached
for mf in $FIX; do
  m=${mf%%:*}; f=${mf#*:}
  ready $m || { echo "fix $m $f: paths not ready"; continue; }
  for k in com peak; do
    D=$O/fix_${m}_${f}_$k
    [ -s $D/result.json ] && continue
    spec="${m}_$k=$R/${m}_${f%_every8}/$SPLIT/$k"; [[ $f == *_every8 ]] && spec="$spec,every=8"
    echo "=== fix $m $f $k start $(date)"
    $GE fixations --split $SPLIT --pred "$spec" --out $D ${MAX_CLIPS:+--no-sweep} 2>&1 | { grep --line-buffered -v "^INFO:pupil_labs" || true; }
    [ -s $D/result.json ] || { echo "fix $m $f $k FAILED"; fail=1; }
  done
done
$PY $R/report3.py > /dev/null 2>&1 && echo "report3 tables updated"
echo "score3 SPLIT=$SPLIT SET=$SET end $(date) (fail=$fail)"
exit $fail
