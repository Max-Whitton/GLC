# Gazelle evaluation code

Scores GLC / V-JEPA GLC predictions on the Gazelle child-view dataset. Everything goes through one scoring package,
`gaze_eval`; the other folders are job scripts that run it for particular sets of models.

The code is a copy of its working locations on TACC (`/work2/11913/maxwh/stampede3`, called `$ROOT` below). Scripts keep
those absolute paths, so change them for another system. No data, predictions, checkpoints or scores are included.

## How the pieces fit together

```
checkpoint
   |
   |  1. predict (GPU)      tools/glc_gazelle_paths.py   dataset v1
   |                        tools/glc_v2_paths.py        dataset_v2 (utterance clips)
   v
com/ peak/ sample/  gaze paths              fixprob/  per-frame fixation probability
   |                                           |      (only with --shawn-fix)
   |  2. score (CPU): python -m gaze_eval ...  |
   |                                           |
   +-- spatial     is the gaze in the right    +-- direct   are the model's own fixations
   |               place?                                   timed right?
   +-- dynamics    does the path move like
   |               human gaze?
   +-- fixations   detect fixations on the path:
   |               are they timed right?
   v                                           v
3. tables: gaze_eval report, three_set_eval/report3.py, v2utt_eval/report_v2.py
```

| folder | what it is | original location |
|---|---|---|
| `gaze_eval/` | the scoring package; its README defines every metric and file format | `$ROOT/gaze_eval` |
| `three_set_eval/` | all dataset v1 models under three protocols (below), one table | `$ROOT/runs/glc_paths_3sets` |
| `v2utt_eval/` | the same metrics on dataset_v2 utterance clips, plus baselines and a per-experiment breakdown | `$ROOT/runs/v2utt_eval` |
| `dataset_v2/` | builds dataset_v2 and its GLC training index | `$ROOT/dataset_v2` |
| `ls6/` | Lonestar6 versions of the prediction and scoring jobs | `ls6/handoff` |

### What each metric answers

| command | input | main numbers | needs optic flow |
|---|---|---|---|
| `spatial` | gaze paths | AUC-Judd, F1, AAE on ground-truth fixation frames | no |
| `dynamics` | gaze paths | ADE, DTW, step-length ratio, JSD | no |
| `fixations` | gaze paths | tIoU F1@0.25 and tIoU AUC, fixations found by a velocity detector | yes |
| `direct` | fixation probabilities | tIoU F1@0.25 and tIoU AUC, fixations predicted by the model | no |

`fixations` and `direct` use the same ground truth (the `fixation` labels in `data_jsons`), matching and AUC. They differ
only in where the predicted fixations come from, and in what is swept:
- `fixations` sweeps the detector's settings and picks the best F1@0.25;
- `direct` sweeps the probability threshold, the merge distance (`max_gap`) and the minimum fixation length (`min_len`),
  and picks the best AUC.

## Setup

- **Prediction:** the `glc` environment, with `PYTHONPATH` set to this repository. Configs with `AUDIO.ENABLE` also need
  torchaudio (on Stampede3: add `$ROOT/envs/audio-overlay` to `PYTHONPATH`).
- **Scoring:** the `fixation` environment (numpy, scipy, pandas, OpenCV, and the dependencies of the `pupil_labs` Neon
  detector). `spatial` imports GazeFlow's metric functions and `fixations` imports the Neon detector; neither is copied
  here.
- **Data:** `data_jsons/<split>.json` for ground truth and `gazelle/frames/<experiment>/<subject>.tar` for images.

```
ROOT=/work2/11913/maxwh/stampede3
PY=$ROOT/envs/fixation/bin/python
P=/path/to/predictions/mymodel        # step 1 writes $P/<split>/{com,peak,sample}
OUT=/path/to/results
```

Run steps 1 and 2 as batch jobs, not on a login node. The detector sweep in `fixations` is the slow part (hours on a CPU
node).

## Scoring one model on dataset v1

**1. Predict** (GPU). Repeat for val_chunk, val_kid and val_exp; `--shard i/n` splits a run over n GPUs.

```
cd <this repository>
PYTHONPATH=$PWD $ROOT/envs/glc/bin/python tools/glc_gazelle_paths.py \
    --cfg configs/Gazelle/VJEPA21_L_8x8_FIX.yaml --ckpt checkpoint_epoch_00015.pyth \
    --split val_kid --frames sampled --out $P/val_kid
```

- `--frames sampled` (default): the model predicts only its own frames (0, 8, 16, ... for 8x8) and the rest are
  interpolated. **Use this for 8x8 models**; a 64x1 model predicts every frame this way.
- `--frames tiled`: offset windows are interleaved so that an 8x8 model predicts every frame. This adds frame-to-frame
  jitter; it is used for set C below.
- `com` is the heatmap's center of mass, `peak` its brightest cell, `sample` 50 random draws.

**2. Score** (CPU), from `gazelle_eval/gaze_eval`:

```
# once per split: optic flow for the fixation detector
$PY -m gaze_eval flow --split val_chunk
$PY -m gaze_eval flow --split val_kid

$PY -m gaze_eval spatial  --split val_kid --pred mymodel=$P/val_kid/com center --frames all --out $OUT/spatial.json
$PY -m gaze_eval dynamics --split val_kid --pred mymodel=$P/val_kid/com --out $OUT/dynamics.json

# fixations from the path, with the detector tuned on val_chunk
$PY -m gaze_eval fixations --split val_kid --pred mymodel=$P/val_kid/com \
    --tune-split val_chunk --tune-pred mymodel=$P/val_chunk/com --out $OUT/fix_mymodel
```

- **Pick settings on val_chunk** and apply them unchanged to val_kid and val_exp. `direct` does this by default;
  `fixations` tunes on the split it scores unless you pass `--tune-split`.
- **Comparing models:** give all of them to one `dynamics` call (`--pred a=... b=...`), because the JSD histogram bins
  span the methods in the call.
- `slurm/evaluate.sbatch` runs `flow`, `gt`, `fixations`, `dynamics` and `report` for several methods in one job.

**3. Table:** `$PY -m gaze_eval report --dynamics $OUT/dynamics.json --fixations mymodel=$OUT/fix_mymodel --out $OUT/table`

## Directly predicted fixations

For checkpoints with a per-frame fixation head `fixation_head` (wsashawn's models). The `FIX_HEAD` of this repository's
own models is not exported by the prediction tool yet.

```
# 1. predict: adds $P/<split>/fixprob. Tiled, so every frame has a probability. All three splits.
... tools/glc_gazelle_paths.py ... --frames tiled --shawn-fix --out $P/val_kid FIX_HEAD.ENABLE False

# 2. sweep threshold x merge distance x minimum length on val_chunk, then score all three splits
$PY -m gaze_eval direct --pred mymodel=$P,every=8 --out $OUT/direct_mymodel
```

- `$P` is the folder **above** the split folders here, because one call scores every split.
- `,every=8` keeps an 8x8 model's frames 0, 8, 16, ... and interpolates between them. Leave it out for a model that
  predicts every frame.
- `--cover OTHER` scores only the frames another model predicted too. Use it whenever one model covers fewer frames;
  scores on different frames are not comparable.
- Compare with the printed `always-fixation AUC` (every frame called a fixation). It is high where fixations fill most of
  the clip.

## Three-set evaluation (all dataset v1 models)

| set | frames scored | 8x8 models | 64x1 models |
|---|---|---|---|
| A | 0, 8, 16, ... | their own frames | reduced to the same frames |
| B | all | interpolated between their own frames | predict all |
| C | all | predict all (`--frames tiled`) | same as B |

Fixation tIoU is always scored at every frame; in set A the paths are first reduced to frames 0, 8, 16, ... and
interpolated.

1. Write paths to `$ROOT/runs/glc_paths_3sets/<model>_sampled/<split>/`, and for 8x8 models also `<model>_tiled/<split>/`.
   Put a file named `DONE` in each finished split folder. Examples: `face_eval.sbatch` (8x8), `ws64_paths.sbatch` (64x1).
2. Add the model's name to `MODELS` and the fixation lists in `score3.sbatch` and `score3_submit.sh`, and to `MODELS` in
   `report3.py`. A 64x1 model must also be treated like `v64` wherever `v64` appears.
3. `bash score3_submit.sh --status` shows what is ready. `bash score3_submit.sh` submits one CPU job per split and set;
   finished parts are skipped, so it is safe to rerun.
4. `python report3.py` writes `scores/report3.md` and `.csv` (each job also does this when it ends).

The tIoU columns of this report use detector settings tuned on the split being scored. They are slightly optimistic, and
not comparable with numbers tuned on val_chunk. `direct` results are not part of this report.

## dataset_v2 (utterance clips)

One clip per utterance that refers to an object, with its own splits. `gaze_eval` reads them as `v2_val_chunk`,
`v2_val_kid` and `v2_val_exp`; `--ref-type noun` or `pronoun` (before the command) keeps only those utterances.

1. `v2utt_eval/paths.sbatch`: paths from `tools/glc_v2_paths.py`. Baselines: `ootb_paths.sbatch`.
2. `SPLIT=val_kid sbatch v2utt_eval/score.sbatch`: sets A and B. Baselines: `score_ootb.sbatch`.
3. `python v2utt_eval/report_v2.py`: the table. `per_expt/`: scores per experiment.

`glc_v2_paths.py` does not pass face, hand or audio inputs. v1-trained models may have trained on children in the v2 val
splits.

## Things to know when reading scores

- Splits: val_chunk is held-out chunks from training subjects, val_kid held-out children, val_exp held-out experiments.
- 1,286 of the 2,197 val_exp clips have no frames on disk, so val_exp scores cover the other 911.
- Scores logged during training use GLC's own clips and metrics. Do not compare them with the numbers here.
