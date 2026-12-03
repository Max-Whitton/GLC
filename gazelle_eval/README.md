# Gazelle evaluation code

Snapshot (2026-12-03) of the code that scores GLC / V-JEPA GLC gaze predictions on the Gazelle child-view
dataset. It was copied from its working locations on TACC `/work2/11913/maxwh/stampede3` (and the Lonestar6
handoff folder); the scripts still use those absolute paths, so set them for your own system before running.
No data, predictions, checkpoints or scores are included.

| folder | what it is | original location |
|---|---|---|
| `gaze_eval/` | scoring package: spatial (AUC-Judd, F1, AAE on fixation frames), dynamics (ADE, DTW, step ratio, JSD), fixation detection sweep and temporal-IoU F1/AUC, report tables. `python -m gaze_eval --help`; see its README | `stampede3/gaze_eval` |
| `three_set_eval/` | three-set protocol on dataset v1 (A: frames 0, 8, 16, ...; B: every frame, 8x8 interpolated; C: every frame predicted): `score3.sbatch`, `score3_submit.sh`, `report3.py`, and the job chains used for single models | `stampede3/runs/glc_paths_3sets` |
| `v2utt_eval/` | eval of the dataset_v2 utterance-window models (sets A, B): gaze paths (`paths.sbatch` -> `tools/glc_v2_paths.py`), scoring (`score.sbatch`), off-the-shelf baselines (`*ootb*`), tables (`report_v2.py`), per-experiment breakdown (`per_expt/`) | `stampede3/runs/v2utt_eval` |
| `dataset_v2/` | builds dataset_v2 (one clip per object-referring parent utterance, its own split) and its GLC training index | `stampede3/dataset_v2` |
| `ls6/` | Lonestar6 job scripts (GPU path generation, CPU scoring, chains), task list and environment requirements | `ls6/handoff` |

Gaze paths come from `tools/glc_gazelle_paths.py` (dataset v1) and `tools/glc_v2_paths.py` (dataset_v2) in
this repository. The spatial metrics reuse GazeFlow's metric functions (`GazeFlow/src/gazeflow/metrics.py`,
imported, not copied), and fixation detection uses the `pupil_labs` Neon detector; both must be installed.
