# Gazelle dataset_v2: one clip per object-referring parent utterance (built 2026-11-18)

Each clip is the frames spanned by one parent utterance that refers to an object, so its length equals the
utterance's length in frames. A clip carries per-frame gaze xy and fixation labels and its utterance text,
like the v1 records. Built by `build_dataset_v2.py` (docstring has every rule); `build.log` is the last run.

## Which utterances (user decisions, 2026-11-18)
- **Object reference** means either of these (word-list rule, no coreference resolution, so some non-object
  "that"s are included):
  - `ref_type=noun`: a concrete noun or toy name (rosetta_speech/tag_referential.py);
  - `ref_type=pronoun`: no such noun, but it / this / that / these / those / them.
- **>= 90% of the utterance's frames are annotated.** No minimum length: clips are 3 to several hundred frames,
  mean 42.
- Clip frames are the annotated frames with t_start <= timestamp < t_end. Utterances and annotation frames share
  the system clock (speech_clips/README.md).

## Files
- `train.json`, `val_chunk.json`, `val_kid.json`, `val_exp.json`: one clip per line.
  - Clip fields: clip_id (= utt_id), expt_id, subject_id, kid_id, subject_dir, tar (under gazelle/), t_start,
    t_end, cam_rate, text, text_en, lang, ref_type, ref_words (made-up names as "toy <n>"), novel_words (the made-up names as spoken), pronoun_words, timing_note, n_frames, coverage,
    n_gaze, source_chunks (v1 `split:idx:trial:chunk`), utterances (every utterance overlapping the clip), frames.
  - `frames`: copied unchanged from data_jsons (timestamp, frame_num, frame_path, raw gaze_x/gaze_y (not
    rescaled; null = missing), ROIs, fixation, fixation_source).
  - Images: gazelle/frames tars, as in v1.
- `clips.csv`: the same clips without frames.
- `statistics.json`: counts, the split, leakage checks.

## Counts
29,213 clips (20,179 noun, 9,034 pronoun), 1.23 M frames.
Dropped: 4,908 utterances with no annotated frame, 3,442 with < 90% coverage.

## Split (seed 0, ~5% of clips each, same three kinds as v1)
| split | clips | % | frames | experiments | kids |
|---|---:|---:|---:|---:|---:|
| train | 24,693 | 84.5 | 1,030,630 | 18 | 273 |
| val_chunk | 1,478 | 5.1 | 63,317 | 18 | 236 |
| val_kid | 1,461 | 5.0 | 71,357 | 12 | 14 |
| val_exp | 1,581 | 5.4 | 68,019 | 3 (43, 58, 79) | 36 |

- **val_exp:** experiments linked by shared kids form groups. Two groups dominate: 12/15/27/70-75 hold 48% of
  utterances and 351/353 hold 26%. So val_exp is at least two whole groups totaling 4-6%, none above 75% of it.
  Its kids appear nowhere else.
- **val_kid:** whole kids from the other experiments, ~5%, and every experiment keeps train clips.
- **val_chunk:** ~5% of each experiment's clips, stratified. It is drawn in units of clips that share frames or
  a v1 source chunk, so no frame is in two splits.
- **Checks:** all zero (statistics.json). 167 frames belong to two overlapping utterances, always within one
  split.

## Caveats
- **Not the v1 split.** v1 val experiments 29/41/79/81 have little or no speech here. Many v2 val kids were in v1
  train, so evaluate v1-trained models on v2 val with that in mind.
- **Gaps.** About 11% of clips have short gaps in frame_num (the 90% rule allows them), and some frames have null
  gaze (n_gaze < n_frames).
- **Short clips.** Clips are shorter than the models' 64-frame windows (median ~37 frames); loaders must pad or
  add context.
