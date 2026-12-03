"""GazeFlow's spatial metrics (AUC-Judd, adaptive F1 / precision / recall, AAE) on Gazelle, on fixation frames only.

The metric functions are GazeFlow's own (``GazeFlow/src/gazeflow/metrics.py``, imported, not copied) and the
protocol follows ``GazeFlow/scripts/evaluate.py`` (user decisions, 2026-11-11):
  - frames: 8 evenly spaced frames per clip, ``round(linspace(0, T - 1, min(8, T)))``; of those only frames whose
    data_jsons ``fixation`` label is 1 and whose ground-truth gaze is valid are scored
  - maps on the clip's frame in reference pixels (frame scaled so its diagonal is 800 px, i.e. 640 x 480 for 4:3),
    GazeFlow's SIGMA = 25 px Gaussian; the prediction map is built from the method's K points at that frame
    (K = 1 gives a single Gaussian blob), the ground-truth map from the one ground-truth gaze point
  - AUC-Judd per frame, averaged per clip, then over clips; F1 / P / R from recall and precision averaged over all
    scored frames, at the threshold (of 51) with the best F1; AAE between the prediction map's center of mass and
    the ground-truth point, with GazeFlow's assumed 60 deg vertical field of view (written for EGTEA, not
    Gazelle's camera: compare models with each other, not the absolute degrees)
  - a frame where the method has no finite point gets an empty prediction map (AUC 0.5, center-of-mass at the
    frame center); such frames are counted in ``frames_without_prediction``. Clips missing from a method's files
    are skipped for that method.
Method `center` is the center-bias baseline: one point at the frame center.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("/work2/11913/maxwh/stampede3/GazeFlow/src")))
from gazeflow.metrics import (  # noqa: E402
    adaptive_f1_frame, adaptive_f1_from_averages, auc_judd, average_angular_error, heatmap_center_of_mass,
    points_to_fixation_map, points_to_heatmap,
)

from . import data  # noqa: E402

SIGMA = 25.0
N_EVAL_FRAMES = 8
F1_THRESHOLDS = np.linspace(0, 1, 51)


def eval_frames(clip, frames="gazeflow", stride=1):
    """Frame indices scored for this clip, of those labeled fixation=1 with valid ground-truth gaze:
    frames="gazeflow": GazeFlow's 8 evenly spaced frames; "all": every frame. stride=N keeps only frames
    0, N, 2N, ... (with "all": every Nth frame of the clip)."""
    T = len(clip["fix"])
    if frames == "all":
        n = np.arange(0, T, stride)
    else:
        n = np.round(np.linspace(0, T - 1, min(N_EVAL_FRAMES, T))).astype(int)
        n = n[n % stride == 0]
    return [int(i) for i in n if clip["fix"][i] == 1 and np.isfinite(clip["gaze_ref"][i]).all()]


def map_size(clip):
    s = data.ref_scale(clip["w"], clip["h"])
    return int(round(clip["h"] * s)), int(round(clip["w"] * s))


def score_clip(task):
    """(clip, {method: (K, T, 2) or None}) -> {method: (frame AUCs, frame AAEs, recalls, precisions, n_empty)}."""
    clip, samples, mode, stride = task
    h, w = map_size(clip)
    out = {}
    frames = eval_frames(clip, mode, stride)
    gt = {}
    for n in frames:
        pt = clip["gaze_ref"][n][None]
        gt[n] = (points_to_heatmap(pt, h, w, SIGMA), points_to_fixation_map(pt, h, w), (float(pt[0, 0]), float(pt[0, 1])))
    for name, s in samples.items():
        if s is None:
            continue
        aucs, aaes, rec, prec, empty = [], [], [], [], 0
        for n in frames:
            gt_map, fix_map, gt_xy = gt[n]
            if fix_map.sum() == 0:  # ground-truth point rounds outside the map (on its far edge)
                continue
            pts = s[:, n] if n < s.shape[1] else np.empty((0, 2))
            pts = pts[np.isfinite(pts).all(1)]
            empty += len(pts) == 0
            pred_map = points_to_heatmap(pts, h, w, SIGMA)
            aucs.append(auc_judd(pred_map, fix_map))
            r, p = adaptive_f1_frame(pred_map, gt_map, F1_THRESHOLDS)
            rec.append(r)
            prec.append(p)
            aaes.append(average_angular_error(heatmap_center_of_mass(pred_map), gt_xy, h, w))
        out[name] = (aucs, aaes, rec, prec, empty)
    return clip["id"], out


def evaluate(methods, clips, workers=8, frames="gazeflow", stride=1):
    """methods: {name: {clip id: (K, T, 2)}} (or name 'center' -> None) -> {name: metrics}.
    frames / stride: which frames are scored (see eval_frames)."""
    from concurrent.futures import ProcessPoolExecutor

    clips = [c for c in clips if c["w"] is not None]
    tasks = []
    for c in clips:
        samples = {}
        for name, paths in methods.items():
            if paths is None:  # center bias
                h, w = map_size(c)
                samples[name] = np.tile([[w / 2.0, h / 2.0]], (len(c["fix"]), 1))[None]
            else:
                samples[name] = paths.get(c["id"])
        tasks.append((c, samples, frames, stride))
    acc = {n: {"clip_auc": [], "clip_aae": [], "rec": [], "prec": [], "frames": 0, "empty": 0, "missing_clips": 0}
           for n in methods}
    with ProcessPoolExecutor(workers) as pool:
        for (cid, res), (c, samples, _, _) in zip(pool.map(score_clip, tasks, chunksize=8), tasks):
            for n in methods:
                if samples[n] is None:
                    acc[n]["missing_clips"] += 1
                    continue
                aucs, aaes, rec, prec, empty = res[n]
                if aucs:
                    acc[n]["clip_auc"].append(np.mean(aucs))
                    acc[n]["clip_aae"].append(np.mean(aaes))
                acc[n]["rec"] += rec
                acc[n]["prec"] += prec
                acc[n]["frames"] += len(aucs)
                acc[n]["empty"] += empty
    out = {}
    for n, a in acc.items():
        if not a["rec"]:
            out[n] = {"num_clips": 0, "num_frames": 0, "missing_clips": a["missing_clips"]}
            continue
        f1, p, r = adaptive_f1_from_averages(np.mean(np.stack(a["rec"]), 0), np.mean(np.stack(a["prec"]), 0))
        out[n] = {"num_clips": len(a["clip_auc"]), "num_frames": a["frames"], "AUC": float(np.mean(a["clip_auc"])),
                  "F1": f1, "Precision": p, "Recall": r, "AAE": float(np.mean(a["clip_aae"])),
                  "frames_without_prediction": a["empty"], "missing_clips": a["missing_clips"]}
    return out
