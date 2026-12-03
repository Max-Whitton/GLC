#!/bin/bash
# GazeFlow zero-shot samples (K=50) on one Gazelle split on Lonestar6, one shard per GPU, then gaze_eval
# (dynamics of gazeflow alone + fixation sweep) on them. Port of stampede3/GazeFlow/scripts/sample_gazelle.sbatch.
#
#   SPLIT=val_exp   sbatch -A <ls6 allocation> gazeflow_samples_ls6.sbatch
#   SPLIT=val_chunk sbatch -A <ls6 allocation> gazeflow_samples_ls6.sbatch
#   smoke test:     SPLIT=val_exp MAX_CLIPS=2 OUT_SUFFIX=_smoke sbatch -A ... -t 00:30:00 gazeflow_samples_ls6.sbatch
# Needs the gazeflow env (bash setup_envs_ls6.sh gazeflow). ~4 h per split on 2 GPUs on Stampede3; with 3 A100s
# expect ~3 h, plus the fixation sweep (~2.5 h for K=50). Resumable: resubmit with the same SPLIT to continue.
# STEPS=samples runs only the GPU sampling; STEPS=eval only the gaze_eval scoring (no GPU needed; default both).
#SBATCH -J gazeflow-samples
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o /work2/11913/maxwh/ls6/handoff/logs/%x-%j.out

set -euo pipefail
ROOT=/work2/11913/maxwh/stampede3
ENVS=${ENVS:-/work2/11913/maxwh/ls6/envs}
SPLIT=${SPLIT:?set SPLIT (val_exp, val_chunk or val_kid)}
OUT=$ROOT/runs/gazeflow_gazelle/$SPLIT${OUT_SUFFIX:-}
STEPS=${STEPS:-samples,eval}
NG=$(nvidia-smi -L 2>/dev/null | wc -l || true)
echo "SPLIT=$SPLIT STEPS=$STEPS GPUs=$NG OUT=$OUT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
export HF_HUB_OFFLINE=1

if [[ $STEPS == *samples* ]]; then
cd $ROOT/GazeFlow
pids=()
for g in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$g $ENVS/gazeflow/bin/python scripts/sample_gazelle.py --split $SPLIT --output-dir "$OUT" \
      --shard $g/$NG ${MAX_CLIPS:+--max-clips $MAX_CLIPS} &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
fi
[[ $STEPS == *eval* ]] || { echo "done (samples only) $(date)"; exit 0; }

# scoring with gaze_eval (ground truth: data_jsons). The cross-model table re-runs `dynamics` over every model.
cd $ROOT/gaze_eval
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
GE="$ENVS/fixation/bin/python -m gaze_eval ${MAX_CLIPS:+--max-clips $MAX_CLIPS}"
$GE dynamics --split $SPLIT --pred gazeflow="$OUT" --out "$OUT/dynamics.json"
$ENVS/fixation/bin/python -m gaze_eval flow --split $SPLIT
SW=(); [ -n "${MAX_CLIPS:-}" ] && SW=(--no-sweep)
$GE fixations --split $SPLIT --pred gazeflow="$OUT" --out "$ROOT/runs/gaze_eval_$SPLIT/fixations/gazeflow${OUT_SUFFIX:-}" \
    "${SW[@]}" 2>&1 | { grep --line-buffered -v "^INFO:pupil_labs" || true; }
echo "done $(date)"
