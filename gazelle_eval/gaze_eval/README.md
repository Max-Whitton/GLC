# gaze_eval: gaze-path evaluation on Gazelle

One package for everything downstream of a model's predicted gaze paths:

| step | command | what it does |
|---|---|---|
| optic flow | `flow` | scene-camera optic flow per clip, cached (needed by the fixation detector; once per split) |
| ground truth | `gt` | summary of the ground-truth fixations of a split |
| fixations | `fixations` | Neon I-VAT fixation detection on predicted gaze, detector-setting sweep, tIoU F1 and AUC |
| direct fixations | `direct` | tIoU F1 and AUC of fixations a model predicts itself (per-frame probability), with a sweep over threshold, merge distance and minimum length; no detector or optic flow |
| dynamics | `dynamics` | ADE, DTW, step-length ratios and JSD against the human gaze |
| spatial | `spatial` | GazeFlow's spatial metrics (AUC-Judd, adaptive F1 / P / R, AAE) on fixation=1 frames: GazeFlow's 8 frames per clip (default) or `--frames all`; `--subsample N` keeps frames 0, N, 2N, ... only (see `gaze_eval/spatial.py`) |
| table | `report` | one CSV/Markdown table from the dynamics and fixation results |

Ground truth comes from **`/work2/11913/maxwh/stampede3/data_jsons/<split>.json`**:
- **fixations:** the per-frame `fixation` labels, used as given, with no detector run on the human gaze;
- **gaze:** the per-frame `gaze_x`/`gaze_y`, used for the dynamics metrics.

## Running it

Use the Stampede3 `fixation` env (`/work2/11913/maxwh/stampede3/envs/fixation/bin/python`) or the Lonestar6 one
(`/work2/11913/maxwh/ls6/envs/fixation/bin/python`). Either has numpy, scipy, pandas, OpenCV and the Neon detector's
dependencies. Run from this folder, or `pip install -e .` into the env.

```
cd /work2/11913/maxwh/stampede3/gaze_eval
PY=/work2/11913/maxwh/stampede3/envs/fixation/bin/python
$PY -m gaze_eval flow --split val_kid                         # once; ~minutes on a full node
$PY -m gaze_eval fixations --split val_kid --pred mymodel=/path/to/parts --out results/mymodel
$PY -m gaze_eval dynamics  --split val_kid --pred a=/path/a b=/path/b --out results/dynamics.json
$PY -m gaze_eval report --dynamics results/dynamics.json --fixations a=results/a b=results/b --out results/table
```

The batch job runs all of it on one CPU node: `slurm/evaluate.sbatch` (see its header). For example, on Stampede3:

```
METHODS="human gazeflow=/work2/.../gazeflow_gazelle/val_kid mymodel=/path/parts" OUT=/work2/.../results \
  sbatch -A CDA26011 slurm/evaluate.sbatch
```

`dynamics --subsample N` scores only frames 0, N, 2N, ... of both ground truth and predictions (steps become
N-frame steps; applied after `--every`).

The global option `--max-clips N` (before the command) restricts any step to the first N clips, for smoke tests.

## Inputs

Predictions are a folder of `part_*.npz` files, or a single `.npz`.
- Each file maps a clip id to `(K, T, 2)` gaze, in **reference pixels** (each subject's frame scaled so its
  diagonal is 800 px).
- **K** is the number of sampled paths (1 for a deterministic model). **T** runs over the clip's frames.
- NaN means "no prediction at this frame". Without `every` (below) the detector interpolates over it, but the
  dynamics metrics need a value on every frame, so use `every` for a model that predicts only some frames.
- GazeFlow's `sample_gazelle.py` and GLC's `tools/glc_gazelle_paths.py` write this format.

**Sparse models (every Nth frame).** Add `,every=N` to a method (`name=path,every=8`), or pass `--every 8` to apply
it to every method of a `fixations`/`dynamics` call (`--offset M` / `,offset=M` shifts the first kept frame). Only
frames 0, N, 2N, ... of each clip are kept and the frames in between are linearly interpolated (held constant
after the last kept frame); kept frames that are NaN are skipped. This works whether the file has a prediction on
every frame (e.g. GLC's 2026-11-04 tiled paths, which it then reduces to every 8th frame) or only on the sampled
frames (NaN elsewhere). `result.json` and `dynamics.json` record which frames each method used. For an 8x8 GLC model
the kept frames of tiled paths are close to, but not exactly, the model's own sampled-frame predictions: near a
clip's end the tiling averages two windows on some frames.

The method name `human` stands for the ground-truth gaze itself. Running `fixations` on it shows how well the
detector reproduces the ground-truth labels from perfect gaze: an upper reference for any model scored the same way.

### Clips

Clips are cut exactly as GazeFlow cuts them, so clip ids match its prediction files:
- a data_jsons chunk is split wherever more than 3 frame numbers are skipped;
- pieces shorter than 16 frames are dropped;
- the id is `e<expt><subject dir>-t<trial>-c<chunk>-p<piece>`;
- frame t of a clip is at t / 30 s.

The data_jsons files hold the same chunks, frames and gaze as `gazelle/annotations` (checked frame by frame for
val_kid, val_chunk and val_exp), plus `fixation` and `fixation_source`.

## Definitions

**Ground-truth fixations.**
- The `fixation` labels are 1/0 per annotated frame.
- Frames a chunk skips inside a clip (at most 3 in a row) take the label on both sides when the two sides agree,
  and 0 otherwise. So a fixation continues through a short annotation gap, but never starts or ends inside one.
- A fixation event is a run of fixation frames, `[first frame, last frame + 1) / 30` s.
- Labels are used as given, including on frames whose gaze the cleaning below marks missing (7,942 fixation frames
  in val_kid). `fixation_source` is `computed_max`, `computed` or `device` per chunk; `gt` reports counts by source.

**Ground-truth gaze (dynamics).** Cleaning follows GazeFlow's loader (user decisions of 2026-11-04):
- 1280x720 subjects' gaze is rescaled from 640x480 space;
- gaze outside the frame is missing;
- the (1, 1) sentinel is missing, as are runs of 10 or more identical gaze values.

**Fixation detection.**
- The detector is Pupil Labs' Neon I-VAT detector. It is imported from `fixation/src` and not copied here, because
  its license is "Proprietary"; set `FIXATION_SRC` to use another checkout.
- Its inputs are the predicted path (frame pixels), the clip's optic flow, and a camera matrix scaled from Neon's
  1600x1200 scene camera.
- Velocity threshold: `610 px/s * sqrt(W*H / (1600*1200)) * thr0_mult`.
- Predicted fixations become per-frame labels (frame t is in a fixation when t / 30 lies inside a detected one),
  then events, by the same rule as the ground truth.

**Detector-setting sweep** (`fixations.py`).
- **Coarse grid:** thr0_mult {0.25..4} x gain {0..1.5} x min_len {0.04..0.3 s} x ang_thr {1..8 deg} x
  time_thr {0.01..0.1 s}, 4,800 settings plus the Neon default.
- **Fine grid:** around the best coarse setting, about 900 more.
- **Selection:** the highest F1 at IoU 0.25 wins ("tuned"). The Neon default (thr0_mult 1, gain 0.6, min_len
  0.07, ang_thr 2, time_thr 0.02) is reported too ("default").
- During the search a K-sample method is scored on its first 10 samples; the final scores use all of them.
- By default the setting is tuned on the split it is reported on, which flatters "tuned" slightly. `--tune-split`
  (with `--tune-pred`) tunes on another split instead; `result.json` records which was done.
- `--no-sweep` scores the default only.

**Directly predicted fixations** (`direct.py`), for models with a per-frame fixation head.
- **Events:** probability >= `thr`, then fixations at most `max_gap` frames apart are merged, then fixations shorter
  than `min_len` frames are dropped.
- **Sweep:** thr {0.20..0.95} x max_gap {0, 1, 2, 4, 8, 12} x min_len {1, 2, 3, 4, 6, 8, 12}, 672 settings. The highest
  AUC on `--tune-split` (default val_chunk) is applied unchanged to every split.
- **Frames:** each contiguous stretch of predicted frames is scored as its own clip. `--cover ROOT` keeps only frames
  another model predicted too, for comparing two models on the same frames. `,every=8` uses only an 8x8 model's
  sampled frames, interpolated.
- **Reference:** `always` scores calling every frame a fixation.

```
$PY -m gaze_eval direct --pred ws8=/path/ws8,every=8 --cover /path/ws64 --out results/ws8_direct
```

**tIoU F1 and AUC** (`tiou.py`).
- Temporal IoU is computed between one ground-truth and one predicted fixation.
- Matching is one-to-one, taking the most pairs with IoU above the threshold.
- P = TP / #pred and R = TP / #gt, pooled over the clips; F1 is reported at IoU 0.05 to 0.95.
- **AUC** is the area under F1 vs IoU threshold, divided by the threshold range.
- For K samples, **mean** averages the per-sample pooled scores over samples (the headline). **best** takes, per
  clip, the sample with the best F1: an oracle upper bound, like ADE_best.

**Dynamics** (`dynamics.py`, as in GazeFlow's `evaluate_dynamics.py`).
- **ADE:** mean Euclidean error over valid frames.
- **DTW:** monotone-warping cost divided by the ground-truth length.
- ADE and DTW are averaged over samples (mean) or minimized over them (best), then averaged over clips.
- **Step lengths:** frame-to-frame steps whose two frames have valid ground truth, reported as mean and median
  ratios to the human steps.
- **JSD:** between step-length histograms, with 100 bins spanning humans and **all methods in the same call**.
  So score every method you want to compare in one `dynamics` call.
- Only clips with predictions from every method are scored.

## Outputs

- **`fixations --out DIR`:**
  - `result.json`: tuned and default settings, F1/P/R at 0.25, AUC (mean, best), counts and skipped clips;
  - `curve.csv`: P/R/F1 per IoU threshold for both settings;
  - `grid.csv`: every searched setting;
  - `labels_{tuned,default}.npz`: per-frame predicted fixation labels of sample 0, per clip.
- **`direct --out DIR`:** `result.json` (chosen setting, scores and `always` reference per split) and `grid.csv` (every
  setting on the tuning split).
- **`dynamics --out FILE`:** per-method metrics plus the JSD bin range.
- **`report`:** `table.csv` and `table.md`.

## Files

- `gaze_eval/data.py`: clips, ground-truth gaze and labels from data_jsons
- `gaze_eval/flow.py`: optic flow
- `gaze_eval/detect.py`: detector wrapper
- `gaze_eval/tiou.py`: matching and scores
- `gaze_eval/fixations.py`: sweep
- `gaze_eval/direct.py`: directly predicted fixations
- `gaze_eval/dynamics.py`: dynamics metrics
- `gaze_eval/preds.py`: prediction loading
- `gaze_eval/cli.py`: commands
- `slurm/evaluate.sbatch`: the full run on one CPU node
- `tests/test_basic.py`: data-free checks
- `cache/`: frame sizes and optic flow, shared by all runs; delete it to recompute

Older code that this replaces, kept where it was:
- `fixation/scripts/tiou_f1_sweep.py` (ground truth from the Neon detector on human gaze);
- `fixation/scripts/gazeflow_gt_fixations.py`;
- `GazeFlow/scripts/evaluate_dynamics.py`.
