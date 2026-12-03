#!/bin/bash
# Out-of-the-box baselines on the dataset_v2 val splits (2026-12-02), next to v2utt / v2utt_speech:
#   GPU 0     GLC zero-shot (GLC code, MVIT_B_8x8_CONV, weights/GLC_Ego4D.pyth), GLC_vjepa21/tools/glc_gazelle_paths.py
#             --frames sampled: aligned 8x8 windows, predictions at frames 0, 8, 16, ... (clips < 64 frames: one
#             window, edge frames repeated and discarded), interpolated in between      -> paths/glc_zeroshot/<split>
#   GPUs 1-2  GazeFlow zero-shot samples (K=50), GazeFlow/scripts/sample_gazelle.py, one shard per GPU (all 3 once GLC is DONE) -> paths/gazeflow/<split>
# Clips: gazeflow.gazelle.load_split("v2_<split>") = one clip per utterance span, ids = dataset_v2 clip_id.
# Resumable (finished parts are skipped, a split with DONE is skipped): resubmit until all 6 DONE exist.
#   Lonestar6: sbatch -p gpu-a100-dev -t 02:00:00 -A CDA26011 ootb_paths.sbatch
#SBATCH -J v2-ootb-paths
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A CDA26011
#SBATCH -o logs/%x-%j.out
set -uo pipefail
ROOT=/work2/11913/maxwh/stampede3
ENVS=${ENVS:-$ROOT/envs}
P=$ROOT/runs/v2utt_eval/paths
cd $ROOT/runs/v2utt_eval; mkdir -p logs
export HF_HUB_OFFLINE=1
echo "ootb paths on $(hostname) $(TZ=America/New_York date)"; nvidia-smi -L

glc() {
  for split in val_kid val_chunk val_exp; do
    O=$P/glc_zeroshot/$split
    [ -e $O/DONE ] && continue
    (cd $ROOT/GLC && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$ROOT/GLC $ENVS/glc/bin/python \
        $ROOT/GLC_vjepa21/tools/glc_gazelle_paths.py --cfg configs/Gazelle/MVIT_B_8x8_CONV.yaml \
        --ckpt $ROOT/weights/GLC_Ego4D.pyth --out $O --split v2_$split --frames sampled) \
      >> logs/ootb_glc_$split.log 2>&1 && date > $O/DONE || echo "FAILED glc_zeroshot $split"
  done
}
gazeflow() {
  for split in val_kid val_chunk val_exp; do
    O=$P/gazeflow/$split
    [ -e $O/DONE ] && continue
    ok=1; pids=(); n=${#GF_GPUS[@]}
    for i in "${!GF_GPUS[@]}"; do
      (cd $ROOT/GazeFlow && CUDA_VISIBLE_DEVICES=${GF_GPUS[$i]} $ENVS/gazeflow/bin/python scripts/sample_gazelle.py \
          --split v2_$split --output-dir $O --shard $i/$n) >> logs/ootb_gazeflow_${split}_s${i}of$n.log 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait $p || ok=0; done
    [ $ok = 1 ] && date > $O/DONE || { echo "FAILED gazeflow $split"; return; }
  done
}
# GazeFlow gets all 3 GPUs once GLC is done (resume reads every part_*.npz, so the shard count may change)
if [ $(ls $P/glc_zeroshot/*/DONE 2>/dev/null | wc -l) -ge 3 ]; then GF_GPUS=(0 1 2); gazeflow
else GF_GPUS=(1 2); glc & gazeflow & wait; fi
ls $P/{glc_zeroshot,gazeflow}/*/DONE
echo "end $(TZ=America/New_York date)"
