# Dataset Preparation

## EGTEA Gaze+
1. The EGTEA Gaze+ Dataset could be downloaded via the [official website](https://cbs.ic.gatech.edu/fpv/).

2. After all the videos and gaze labels are downloaded, reorganize the video clips in this structure:

```
egtea
|_ cropped_clips
|  |_ OP01-R01-PastaSalad
|  |  |_ OP01-R01-PastaSalad-1002316-1004005-F024051-F024101.mp4
|  |  |_ OP01-R01-PastaSalad-1004110-1021110-F024057-F024548.mp4
|  |  |_ ...
|  |_ OP01-R02-TurkeySandwich
|  |  |_ OP01-R02-TurkeySandwich-102320-105110-F002449-F002529.mp4
|  |  |_ OP01-R02-TurkeySandwich-105440-106460-F002528-F002558.mp4
|  |  |_ ...
|  |_ ...
|
|_ gaze_data
   |_ OP01-R01-PastaSalad.txt
   |_ OP01-R02-TurkeySandwich.txt
   |_ OP01-R03-BaconAndEggs.txt
   |_ ...
```

## Ego4D

1. The Ego4D dataset could be downloaded following the [official instructions](https://ego4d-data.org/docs/start-here/).

2. We only need to download the videos with gaze annotations. The labels and video ids can be downloaded [here](https://ego4d-data.org/docs/data/gaze/).

3. Gaze annotations are organized in a bunch of csv files. Each file corresponds to a video. Unfortunately, Ego4D hasn't provided a command to download all of these videos yet. You need to download videos via the video ids (i.e. the name of each csv file) using the [CLI tool](https://ego4d-data.org/docs/CLI/) and `--video_uids`.

4. Please reorganize the video clips and annotations in this structure:

```
Ego4D
|_ full_scale.gaze
|  |_ 0d271871-c8ba-4249-9434-d39ce0060e58.mp4
|  |_ 1e83c2d1-ff03-4181-9ab5-a3e396f54a93.mp4
|  |_ 2bb31b69-fcda-4f54-8338-f590944df999.mp4
|  |_ ...
|
|_ gaze
   |_ 0d271871-c8ba-4249-9434-d39ce0060e58.csv
   |_ 1e83c2d1-ff03-4181-9ab5-a3e396f54a93.csv
   |_ 2bb31b69-fcda-4f54-8338-f590944df999.csv
   |_ ...
```

5. Enter `data` directory and replace the path of Ego4D dataset in `preprocessing.py` to the path on your computer. Then run `preprocessing.py` to get video clips and gaze annotation in each frame. They are saved in the folders `clips.gaze` and `gaze_frame_label`.

## Gazelle: optional fixation supervision for GLC

`GLC_Gaze` can jointly learn gaze heatmaps and a binary fixation prediction for
each sampled frame. This feature is **disabled by default**. Frame annotations
use `fixation: 1` for fixation and `fixation: 0` for non-fixation. Missing/null
labels are ignored, never treated as negatives.

Rebuild the index from the enriched annotations into a **new directory**. Run
substantial preparation inside a CPU allocation, not on a login node:

```bash
source /work2/11980/wsashawn/stampede3/envs/glc/bin/activate
cd /work2/11980/wsashawn/stampede3/GLC
python tools/gazelle_prep.py \
  --annotations /work2/11913/maxwh/stampede3/data_jsons \
  --frames /work2/11913/maxwh/stampede3/gazelle/frames \
  --out /work2/11980/wsashawn/stampede3/dataset/gazelle_index_fixation \
  --workers "${SLURM_CPUS_ON_NODE:-16}"
```

Keep any `--gaze-frame` coordinate overrides used to build the original index.
The new NPZ files contain aligned `fixation` arrays (0/1, or -1 for unknown);
the preparation report includes class counts and counts in clip-eligible
segments. Existing gaze-anchored segments and short-gap bridging are unchanged.
Fixation labels on retained frames can supervise classification even when gaze
coordinates are unavailable. Long gaze-missing stretches remain excluded.

Submit training **from a login node**, after checking existing GPU jobs:

```bash
cd /work2/11980/wsashawn/stampede3/GLC
squeue -u "$USER" -p rtx-small
sbatch scripts/gazelle_train.sbatch
```

The launcher defaults to `rtx-small`, account `CDA26011`, 48 hours, the known
node exclusions, and fixation supervision with both loss weights set to 1.0.
It uses the index and annotations paths above and writes each job to
`$SCRATCH/glc_gazelle/$SLURM_JOB_ID`. `INDEX_DIR`, `ANNOTATIONS_DIR`, and
`OUTPUT_DIR` environment variables or trailing config overrides can change
these defaults; `FIXATION.ENABLE False` restores heatmap-only training.

The objective is `heatmap_loss + FIXATION.LOSS_WEIGHT * fixation_loss`.
`FIXATION.POS_WEIGHT` controls the positive-class BCE weight; 1.0 is unweighted.
The existing heatmap loss, temperature, gaze-validity masks, and gaze metrics
are unchanged, including on non-fixation frames. In particular, gaze label
column 2 is **not** the binary fixation target.

Set `GAZELLE.KL_FIXATION_ONLY True` to restrict the training heatmap loss to
frames with both observed gaze and indexed `fixation=1`. Non-fixation and unknown
fixation labels are excluded from that loss only; validation/test gaze metrics,
gaze label columns, and the auxiliary classification objective are unchanged.
This option defaults to false and requires `GAZELLE.MASK_LOSS True` and `kldiv`,
without mixup or detection. It uses the same fixation-aware NPZ index even when
`FIXATION.ENABLE False`; separate label files are not needed.

Training logs `heatmap_loss`, `fixation_loss`, and the globally observed
`fixation_frames` count alongside total loss in JSON logs, TensorBoard, and W&B.
An entirely unannotated batch logs a warning and trains only the heatmap
objective. Old indexes still work with the feature disabled; enabled training
requires an index containing observed fixation targets.

The default `model(inputs)` return remains the heatmap tensor. Training requests
`model(inputs, return_fixation=True)` to obtain `heatmaps` and raw
`fixation_logits` with shape `[B,T]`. Apply sigmoid and a chosen threshold to
these logits when explicitly using binary predictions. Heatmap exports and the
default `return_glc=True` output remain unchanged. Prediction CSVs can also
include fixation probabilities and labels as described below.

With `FIXATION.ENABLE True`, training-time validation also evaluates fixation
classification on every `GAZELLE.VAL_SPLITS` split at the existing evaluation
epochs. It uses the same dense 64-frame windows, 32-frame stride, retained
sequence spans, and linear crossfade weights as gaze validation. Sigmoid
probabilities are blended across overlapping windows **before** thresholding
at 0.5, so each retained frame is scored once. Raw logits and binary decisions
are not averaged. Gaze metrics and heatmap normalization remain unchanged.

The fixation GT comes from each split's indexed `fixation` array, independently
of gaze/ROI validity; `-1` targets are ignored. Each validation split must contain
observed fixation labels within its retained frames. Old, malformed, or entirely
unlabelled validation indexes fail explicitly when the feature is enabled.
Ranks with no sequences or no labelled fixation frames are supported: confusion
counts are merged across ranks before computing the same binary metrics used
in standalone testing.

Per-epoch JSON reports (`OUTPUT_DIR/validation/<split>/epoch_NNN.json`) and
`val_epoch` logs include a separate `fixation` object. TensorBoard keys are
`Val/<split>/fixation/f1`, `.../precision`, `.../recall`, etc.; W&B keys are
`<split>/fixation/f1`, etc., on the split's existing epoch axis. Existing
unprefixed F1/precision/recall keys still refer to gaze heatmaps.
`FIXATION.ENABLE False` restores heatmap-only training and validation.

### Evaluating fixation labels

Rebuild a **separate** index with `tools/gazelle_prep.py` using
`--annotations /work2/11913/maxwh/stampede3/data_jsons`, the existing frame-tar
directory, and the original `--gaze-frame` overrides, if any. Existing indexes
without a `fixation` array cannot evaluate the new labels. Index preparation
is a separate step; the evaluator never modifies source annotations or indexes.

```bash
CKPT=/path/to/dual_head_checkpoint.pyth \
INDEX_DIR=/path/to/rebuilt_fixation_index OUT=/path/to/eval \
  sbatch scripts/gazelle_eval.sbatch val_kid
```

The launcher defaults to `FIXATION_ENABLE=True`; use `FIXATION_ENABLE=False`
for old heatmap-only checkpoints. Set `CFG=/path/to/training_config.yaml`
when the training architecture differs, including LoRA. `ROOT` selects the
checkout (defaults to the submission directory under Slurm, or the script's
checkout locally); `VENV` selects its Python environment. Run from the repository
root when submitting.

With `FIXATION.ENABLE True`, testing requests both model heads and reports
binary metrics under `fixation` in the `test_final` log and
`OUT/<split>/metrics.json`: F1, precision, recall, accuracy, specificity,
balanced accuracy, confusion counts, and labelled/ignored frame counts.
The positive class is `fixation=1`, at a fixed sigmoid threshold of 0.5
(logit >= 0), **not** a threshold fitted to the test set. Counts are accumulated
over the split before computing ratios, not averaged per batch or GPU.
Distributed sampler padding is counted once per clip. Unknown targets (`-1`)
are ignored independently of gaze validity; non-fixation frames still contribute
to the unchanged gaze-heatmap metrics. Undefined precision/recall/F1/specificity
use zero; balanced accuracy is null if either GT class is absent. Missing targets,
zero evaluated labels, non-finite labelled logits, and missing/incompatible
checkpoint fixation-head weights fail explicitly instead of scoring a random head.

CPU execution is already supported. For a **tiny** prepared index, without Slurm:

```bash
NUM_GPUS=0 WORKERS=0 BATCH_SIZE=1 \
CKPT=/path/to/dual_head_checkpoint.pyth \
INDEX_DIR=/path/to/tiny_fixation_index OUT=/path/to/cpu_smoke \
  bash scripts/gazelle_eval.sbatch val_kid
```

This uses two CPU threads by default and skips expensive model profiling.
Keep the checkpoint's frame count and crop sizes; a CPU smoke is not a full
dataset evaluation or GPU/distributed validation.

For warm-starting a heatmap-only checkpoint, use a fresh output directory with
`TRAIN.CHECKPOINT_FILE_PATH /path/to/old_checkpoint.pyth` and
`TRAIN.CHECKPOINT_EPOCH_RESET True`. The new head is initialized from scratch;
do not auto-resume an old run's optimizer into the expanded model. Resume
dual-head runs with matching configuration. With LoRA enabled, retain
`fixation_head` in `LORA.TRAINABLE` (included in the default).

For a GPU smoke run, prepare a small index containing at least one full
per-rank batch, set `CLIPS_PER_GPU=1`, request 30 minutes, and override
`SOLVER.MAX_EPOCH 1 TEST.ENABLE False TRAIN.AUTO_RESUME False LOG_PERIOD 1`.
To isolate training without dense validation dependencies, also override
`GAZELLE.VAL_SPLITS "[]"`. Verify finite component losses, changed fixation-head
parameters after training, checkpoint reload, and the unchanged heatmap-only
default output inside the GPU allocation. CPU unit tests do not establish that
GPU/AMP training succeeds.

### Fixation prediction exports

With `FIXATION.ENABLE True`, `tools/gazelle_predict.py` adds `pred_fix` (sigmoid
probability) and `fix_label` (0/1, or -1 for unknown) to `frames.csv.gz`, and the
existing binary metric fields under `fixation` in `metrics.json`. It requires
compatible trained fixation-head weights, just like standalone testing.

```bash
python tools/gazelle_predict.py \
  --cfg configs/Gazelle/MVIT_B_16x4_CONV.yaml \
  --ckpt /path/to/dual_head_checkpoint.pyth --out /path/to/predictions \
  --splits val_kid --workers 4 \
  GAZELLE.INDEX_DIR /path/to/fixation_index FIXATION.ENABLE True
```

These are clip-based, sampled-frame metrics, not dense training-validation
metrics. `--interp-span` interpolates predictions (including fixation
probabilities) for CSV rows between sampled frames; labels always come directly
from the index. Interpolated rows are not added to the metric counts.
Disabling fixation preserves the existing gaze-only export columns.

### V-JEPA 2.1 encoder

`configs/Gazelle/VJEPA21_L_64x1_FIX.yaml` selects `GLC_VJEPA`: a frozen-by-default
V-JEPA 2.1 ViT-L encoder, feature pyramid, attentive global-token pooler, and GLC
decoder. Its fixation head uses the same final decoder features, `FIXATION.*`
settings, indexed targets, return API, and metric definitions as `GLC_Gaze`.

Only 64 consecutive frames (sampling rate 1) and 256-pixel train/test crops are
supported by this integration; heatmaps are 64x64. Training uses the existing
dense validation protocol, with no clip-validation fallback. Strided V-JEPA
configs, variable-length utterance datasets, and the encoder-based `FIX_HEAD`
implementation are not included.

Set `VJEPA.CHECKPOINT` to the local Meta encoder checkpoint and `VJEPA.GLC_INIT`
to the GLC checkpoint used to initialize shared decoder modules. The latter can
be an empty string for random initialization of those modules. Defaults refer
to the original workspace and must be overridden if those files are elsewhere.
The existing launcher is unchanged:

```bash
CFG=configs/Gazelle/VJEPA21_L_64x1_FIX.yaml \
INDEX_DIR=/path/to/fixation_index ANNOTATIONS_DIR=/path/to/annotations \
  sbatch scripts/gazelle_train.sbatch \
  VJEPA.CHECKPOINT /path/to/vjepa21.pt \
  VJEPA.GLC_INIT /path/to/GLC_Ego4D.pyth
```

Evaluation and prediction must use that same config and encoder checkpoint.
Dense validation still requires the shared evaluation modules and original ROI
annotations documented above.
