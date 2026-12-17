"""Temporal-IoU F1 and AUC of DIRECTLY predicted fixations: a model's per-frame fixation probability turned into
events, with no velocity detector (compare fixations.py, which detects fixations on a predicted gaze path).

  events      probability >= thr -> 1/0 per frame; then fixations at most max_gap non-fixation frames apart are merged;
              then fixations shorter than min_len frames are dropped. Events, matching and AUC as in tiou.py, against the
              same ground truth as fixations.py.
  sweep       every thr x max_gap x min_len; the setting with the highest AUC on the tuning split is applied unchanged
              to every split.
  stretches   each contiguous run of frames that has a prediction is scored as its own clip, with the ground truth cut at
              the same edges. A model that predicts every frame is scored on whole clips. `cover` limits scoring to
              frames that another model predicted too, so that two models can be compared on the same frames.
  reference   "always": every frame called a fixation.

Predictions: ROOT/<split>/fixprob/*.npz (clip id -> (T,) probability, NaN = none; written by glc_gazelle_paths.py
--shawn-fix), or ROOT/<split>/frames.csv.gz with columns tar (under frames/), frame_num, pred_fix.
"""

import itertools
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data, tiou

THR = [round(0.05 * i, 2) for i in range(4, 20)]  # 0.20 .. 0.95
MAX_GAP = [0, 1, 2, 4, 8, 12]
MIN_LEN = [1, 2, 3, 4, 6, 8, 12]
_PROBS, _GTS = [], []  # set before the worker pool forks


def _runs(mask):
    x = np.diff(np.concatenate([[0], np.asarray(mask).astype(np.int8), [0]]))
    return np.flatnonzero(x == 1), np.flatnonzero(x == -1)


def to_labels(prob, thr, max_gap, min_len):
    """(T,) probability -> (T,) 0/1 labels after thresholding, merging and dropping short fixations, in that order."""
    lab = (np.asarray(prob) >= thr).astype(np.int8)
    starts, ends = _runs(lab)
    for a, b in zip(ends[:-1], starts[1:]):
        if b - a <= max_gap:
            lab[a:b] = 1
    for a, b in zip(*_runs(lab)):
        if b - a < min_len:
            lab[a:b] = 0
    return lab


def keep_every(prob, every, offset=0):
    """Keep frames offset, offset + every, ... and interpolate linearly between them (constant past the ends)."""
    keep = np.arange(offset, len(prob), every)
    keep = keep[np.isfinite(prob[keep])]
    return np.interp(np.arange(len(prob)), keep, prob[keep]) if len(keep) else np.full(len(prob), np.nan)


def load_probs(root, split, clips):
    """{clip id: (T,) probability, NaN where not predicted}"""
    d = Path(root) / split
    if (d / "frames.csv.gz").exists():
        import pandas as pd

        df = pd.read_csv(d / "frames.csv.gz", usecols=["tar", "frame_num", "pred_fix"])
        by_frame = dict(zip(zip("frames/" + df.tar, df.frame_num), df.pred_fix))
        out = {}
        for c in clips:
            t0 = next(t for t, p in enumerate(c["frame_paths"]) if p)
            first = int(re.findall(r"\d+", c["frame_paths"][t0].rsplit("/", 1)[-1])[-1]) - t0  # frame_num of clip frame 0
            out[c["id"]] = np.array([by_frame.get((c["tar"], first + t), np.nan) for t in range(len(c["fix"]))], float)
        return out
    files = sorted((d / "fixprob").glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no frames.csv.gz or fixprob/*.npz in {d}")
    out = {}
    for f in files:
        with np.load(f) as z:
            out.update({k: z[k].astype(float) for k in z.files})
    return out


def build_stretches(clips, probs, every=None, offset=0, cover=None):
    """-> (probabilities, ground-truth events) per scored stretch, and counts."""
    ps, gts, n_clips, n_frames = [], [], 0, 0
    for c in clips:
        if c["id"] not in probs:
            continue
        p, gt = probs[c["id"]], data.fill_unknown(c["fix"])
        if len(p) != len(gt):
            raise ValueError(f"{c['id']}: {len(p)} probabilities for {len(gt)} frames")
        if every and every > 1:
            p = keep_every(p, every, offset)
        ok = np.isfinite(p)
        if cover is not None:
            ok &= np.isfinite(cover[c["id"]]) if c["id"] in cover else False
        n_clips += bool(ok.any())
        n_frames += int(ok.sum())
        for a, b in zip(*_runs(ok)):
            ps.append(p[a:b])
            gts.append(data.label_events(gt[a:b]))
    return ps, gts, {"clips": n_clips, "clips_without_prediction": len(clips) - n_clips, "stretches": len(ps),
                     "frames": n_frames}


def score(labels, gts):
    n_gt = np.array([len(g) for g in gts])
    n_pred, tp = np.zeros((len(gts), 1), int), np.zeros((len(gts), 1, len(tiou.THRESHOLDS)), int)
    for i, (lab, gt) in enumerate(zip(labels, gts)):
        ev = data.label_events(lab)
        n_pred[i, 0], tp[i, 0] = len(ev), tiou.match_counts(gt, ev, tiou.THRESHOLDS)
    r = tiou.summarize(n_gt, tp, n_pred, tiou.THRESHOLDS)
    return {"auc": tiou.auc(r, tiou.THRESHOLDS), "f1_0.25": r["f1_0.25"], "precision_0.25": r["precision_0.25"],
            "recall_0.25": r["recall_0.25"], "n_gt": int(n_gt.sum()), "n_pred": int(n_pred.sum())}


def _score_setting(setting):
    return score([to_labels(p, *setting) for p in _PROBS], _GTS)


def sweep(probs, gts, workers=1, grid=None):
    """Every setting's scores, best AUC first."""
    grid = grid or list(itertools.product(THR, MAX_GAP, MIN_LEN))
    _PROBS[:], _GTS[:] = probs, gts
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_score_setting, grid, chunksize=4))
    rows = [dict(zip(("thr", "max_gap", "min_len"), g), **r) for g, r in zip(grid, rows)]
    return sorted(rows, key=lambda r: -r["auc"])


def evaluate(root, load_clips, splits, tune_split, out, every=None, offset=0, cover_root=None, workers=1, meta=None):
    import pandas as pd

    runs = {}
    for s in dict.fromkeys([tune_split, *splits]):
        clips = load_clips(s)
        runs[s] = build_stretches(clips, load_probs(root, s, clips), every, offset,
                                  load_probs(cover_root, s, clips) if cover_root else None)
    grid = sweep(*runs[tune_split][:2], workers)
    setting = {k: grid[0][k] for k in ("thr", "max_gap", "min_len")}
    res = {**(meta or {}), "tune_split": tune_split, "tuned_for": "auc", "setting": setting, "splits": {}}
    for s in splits:
        ps, gts, info = runs[s]
        res["splits"][s] = {**info, **score([to_labels(p, **setting) for p in ps], gts),
                            "always": score([np.ones(len(p), np.int8) for p in ps], gts)}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid).to_csv(out / "grid.csv", index=False)
    json.dump(res, open(out / "result.json", "w"), indent=1)
    return res
