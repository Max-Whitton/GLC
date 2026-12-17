#!/bin/bash
# Gaze dynamics eval of one GLC checkpoint on Lonestar6, end to end on one node:
#   1. GLC gaze paths on GazeFlow's Gazelle clips (GLC/tools/glc_gazelle_paths.py), one shard per GPU.
#      FRAMES=sampled (default): the model predicts only its own sampled frames (0, 8, 16, ... for 8x8) and
#      the frames in between are linearly interpolated. FRAMES=tiled is the 2026-11-04 behavior (windows
#      tiled so every frame is predicted; adds jitter for 8x8 models). Paths: com (heatmap center of mass),
#      peak (heatmap argmax), sample (K=50 draws).
#   2. ADE / DTW / step-length / JSD (gaze_eval dynamics) -> OUT/SPLIT/dynamics.json
#   3. fixation sweep + tIoU F1 / AUC vs the data_jsons labels (gaze_eval fixations) -> OUT/gaze_eval_fix_SPLIT_{com,peak}/
# All code, data and checkpoints are read in place from /work2/11913/maxwh/stampede3 (Stockyard).
#
#   MODEL=vjepa    sbatch -A <ls6 allocation> glc_paths_ls6.sbatch
#   MODEL=fixhead2 sbatch -A <ls6 allocation> glc_paths_ls6.sbatch
#   MODEL=zeroshot sbatch ...   (GLC out of the box: Ego4D weights, 8x8 config)
#   MODEL=ft64     sbatch ...   (GLC 64-frame fine-tuned; 64x1 predicts every frame either way)
#   smoke test:    MODEL=vjepa MAX_CLIPS=2 OUT_SUFFIX=_smoke sbatch -A ... -t 00:20:00 glc_paths_ls6.sbatch
# Three-set eval of 2026-11-18 (HANDOFF_LS6.md section 6; paths only, scored by runs/glc_paths_3sets/score3.sbatch):
#   MODEL=vjepaL|unfrozen|speech|v64|klfix|ftenc|face FRAMES=sampled|tiled STEPS=paths -> runs/glc_paths_3sets/<MODEL>_<FRAMES>/<SPLIT>
#   (v64 predicts every frame, so it has only FRAMES=sampled; it waits for its checkpoint on /work2: exit 99)
# Resumable: resubmit with the same MODEL/SPLIT to continue step 1 (finished parts are skipped).
# STEPS=paths runs only step 1 (GPU); STEPS=eval only steps 2-3, which need no GPU, e.g. on a CPU node:
#   STEPS=eval MODEL=vjepa sbatch -A ... -p normal glc_paths_ls6.sbatch   (default STEPS=paths,eval)
#SBATCH -J glc-paths
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#SBATCH -o /work2/11913/maxwh/ls6/handoff/logs/%x-%j.out

set -euo pipefail
ROOT=/work2/11913/maxwh/stampede3
ENVS=${ENVS:-/work2/11913/maxwh/ls6/envs}
SPLIT=${SPLIT:-val_kid}
case "${MODEL:?set MODEL=vjepa or fixhead2}" in
  vjepa)
    CODE=$ROOT/GLC_vjepa21; CFG=configs/Gazelle/VJEPA21_L_8x8_FIX.yaml
    CKPT=$ROOT/runs/glc_vjepa21_8x8_fix/checkpoints/checkpoint_epoch_00015.pyth
    OUT=$ROOT/runs/glc_paths_vjepa_8x8fix_ls6 ;;
  fixhead2)
    CODE=$ROOT/GLC; CFG=configs/Gazelle/MVIT_B_8x8_CONV_FIX.yaml
    CKPT=$ROOT/runs/glc_ego4d_8x8_fix720_fixhead2/checkpoints/checkpoint_epoch_00015.pyth
    OUT=$ROOT/runs/glc_paths_fixhead2_ls6 ;;
  zeroshot)
    CODE=$ROOT/GLC; CFG=configs/Gazelle/MVIT_B_8x8_CONV.yaml
    CKPT=$ROOT/weights/GLC_Ego4D.pyth
    OUT=$ROOT/runs/glc_paths_zeroshot_ls6 ;;
  ft64)
    CODE=$ROOT/GLC; CFG=configs/Gazelle/MVIT_B_16x4_CONV.yaml
    CKPT=$ROOT/runs/glc_ego4d_64f_fix720/checkpoints/checkpoint_epoch_00015.pyth
    OUT=$ROOT/runs/glc_paths_ft64_ls6 ;;
  # --- three-set eval (2026-11-18): aligned windows (8x8 predicts exactly frames 0, 8, 16, ...) ---
  vjepaL)   # frozen ViT-L 8x8 (job 3703610), re-run with the aligned windows
    CODE=$ROOT/GLC_vjepa21; CFG=configs/Gazelle/VJEPA21_L_8x8_FIX.yaml
    CKPT=$ROOT/runs/glc_vjepa21_8x8_fix/checkpoints/checkpoint_epoch_00015.pyth ;;
  unfrozen) # ViT-L 8x8, encoder fine-tuned (job 3711885)
    CODE=$ROOT/GLC_vjepa21; CFG=configs/Gazelle/VJEPA21_L_8x8_FIX.yaml; OPTS="VJEPA.FREEZE False"
    CKPT=$ROOT/runs/glc_vjepa21_8x8_fix_unfrozen/checkpoints/checkpoint_epoch_00015.pyth ;;
  speech)   # frozen ViT-L 8x8 + parent speech (LS6 dev chain, train-speech-ortho-ref)
    CODE=$ROOT/GLC_vjepa21_speech; CFG=configs/Gazelle/VJEPA21_L_8x8_FIX_SPEECH.yaml
    CKPT=$ROOT/runs/glc_vjepa21_8x8_fix_speech/checkpoints/checkpoint_epoch_00015.pyth
    SRC=${SCRATCH:-/nonexistent}/glc_runs/vjepa_8x8_fix_speech_ortho_ref/checkpoints/checkpoint_epoch_00015.pyth
    if [ ! -e "$CKPT" ] && [ -e "$SRC" ]; then   # LS6 scratch -> /work2 (Stockyard), once
      mkdir -p "$(dirname $CKPT)"; cp "$SRC" "$CKPT.part" && mv "$CKPT.part" "$CKPT"; fi ;;
  v64)      # frozen ViT-L on all 64 frames, 256 px (Stampede3 job 3724345); its watcher copies epoch 15 to /work2
    CODE=$ROOT/GLC_vjepa21; CFG=configs/Gazelle/VJEPA21_L_64x1_FIX.yaml
    CKPT=$ROOT/runs/glc_vjepa21_64x1_fix/checkpoints/checkpoint_epoch_00015.pyth ;;
  klfix)    # frozen ViT-L 8x8, gaze KL loss on eval-GT fixation frames only (Stampede3, runs/klfix_launch.sh, Nov 18)
    CODE=$ROOT/GLC_vjepa21; CFG=configs/Gazelle/VJEPA21_L_8x8_FIX_KLFIX.yaml
    CKPT=$ROOT/runs/glc_vjepa21_8x8_fix_klfix/checkpoints/checkpoint_epoch_00015.pyth ;;
  ftenc)    # frozen ViT-L 8x8 with the user's LoRA fine-tuned V-JEPA encoder (Stampede3 job 3785211, Dec 2)
    CODE=$ROOT/GLC_vjepa21; CFG=configs/Gazelle/VJEPA21_L_8x8_FIX_FTENC.yaml
    CKPT=$ROOT/runs/glc_vjepa21_8x8_fix_ftenc/checkpoints/checkpoint_epoch_00015.pyth ;;
  face)     # frozen ViT-L 8x8 + RetinaFace landmark masks into the decoder (Stampede3 job 3806625, Dec 8)
    CODE=$ROOT/GLC_vjepa21; CFG=configs/Gazelle/VJEPA21_L_8x8_FIX_FACE.yaml
    CKPT=$ROOT/runs/glc_vjepa21_8x8_fix_face/checkpoints/checkpoint_epoch_00015.pyth ;;
  ws8)      # wsashawn run 3664758 epoch 15 (2026-12-15): frozen ViT-L 8x8 like vjepaL, his own fixation head
            # (fixation_head 1x96 vs our fix_head 1x1536, the only key difference), so FIX_HEAD off and those 2 keys allowed
    CODE=$ROOT/GLC_vjepa21; CFG=configs/Gazelle/VJEPA21_L_8x8_FIX.yaml; OPTS="FIX_HEAD.ENABLE False"; PATHS_ARGS="--allow-mismatch"
    CKPT=$ROOT/runs/wsashawn_3664758/checkpoints/checkpoint_epoch_00015.pyth ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
FRAMES=${FRAMES:-sampled}
case $MODEL in
  vjepaL|unfrozen|speech|v64|klfix|ftenc|face|ws8)
    [ $MODEL = v64 ] && [ "$FRAMES" != sampled ] && { echo "v64 predicts every frame: use FRAMES=sampled"; exit 1; }
    [ -e "$CKPT" ] || { echo "not ready: $CKPT"; exit 99; }
    [[ $STEPS == *eval* ]] && { echo "MODEL=$MODEL is scored by runs/glc_paths_3sets/score3.sbatch: use STEPS=paths"; exit 1; }
    OUT=$ROOT/runs/glc_paths_3sets/${MODEL}_$FRAMES ;;
  *) [ "$FRAMES" = sampled ] && OUT=${OUT}_sampled ;;
esac
OUT=$OUT${OUT_SUFFIX:-}
STEPS=${STEPS:-paths,eval}
NG=$(nvidia-smi -L 2>/dev/null | wc -l || true)
CPUS=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
echo "MODEL=$MODEL FRAMES=$FRAMES SPLIT=$SPLIT STEPS=$STEPS GPUs=$NG CPUs=$CPUS OUT=$OUT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# 1. paths (PYTHONPATH picks the right slowfast clone; the env has no slowfast installed)
if [[ $STEPS == *paths* ]] && [ -e "$OUT/$SPLIT/DONE" ]; then echo "paths already done: $OUT/$SPLIT/DONE"
elif [[ $STEPS == *paths* ]]; then
[ "$NG" -ge 1 ] || { echo "no GPU visible (nvidia-smi -L): not running paths"; exit 1; }
cd $CODE
export PYTHONPATH=$CODE
pids=()
for g in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$g $ENVS/glc/bin/python tools/glc_gazelle_paths.py --cfg $CFG --ckpt "$CKPT" \
      --out "$OUT/$SPLIT" --split $SPLIT --frames $FRAMES --shard $g/$NG ${MAX_CLIPS:+--max-clips $MAX_CLIPS} \
      ${PATHS_ARGS:-} ${OPTS:-} &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done   # fail the job if any shard failed
[ -z "${MAX_CLIPS:-}" ] && date > "$OUT/$SPLIT/DONE"   # all shards finished (score3.sbatch waits for this)
unset PYTHONPATH
fi
[[ $STEPS == *eval* ]] || { echo "done (paths only) $(date)"; exit 0; }

# 2-3. gaze_eval (stampede3/gaze_eval): dynamics of com/peak/sample in one call, then the fixation sweep with
# tIoU F1 / AUC on com and peak. Ground truth: data_jsons fixation labels. Optic flow is cached on /work2.
GE="$ENVS/fixation/bin/python -m gaze_eval"
cd $ROOT/gaze_eval
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
$GE ${MAX_CLIPS:+--max-clips $MAX_CLIPS} dynamics --split $SPLIT --out "$OUT/$SPLIT/dynamics.json" \
    --pred glc_com="$OUT/$SPLIT/com" glc_peak="$OUT/$SPLIT/peak" glc_sample="$OUT/$SPLIT/sample"
$GE flow --split $SPLIT   # no-op once cached
SW=(); [ -n "${MAX_CLIPS:-}" ] && SW=(--no-sweep)
for P in com peak; do
  $GE ${MAX_CLIPS:+--max-clips $MAX_CLIPS} fixations --split $SPLIT --pred glc_$P="$OUT/$SPLIT/$P" \
      --out "$OUT/gaze_eval_fix_${SPLIT}_$P" "${SW[@]}" 2>&1 | { grep --line-buffered -v "^INFO:pupil_labs" || true; }
done
echo "done $(date)"
