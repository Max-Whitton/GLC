"""Neon I-VAT fixation detection on a gaze path (Pupil Labs' detector, imported from fixation/src).

The detector code is Pupil Labs' (license "Proprietary"), so it is imported from its checkout rather than copied:
set FIXATION_SRC to another checkout's src/ if needed.

Settings, as in fixation/scripts/tiou_f1_sweep.py (Neon scene camera 1600x1200, thresholds in px scale with the
frame size):
  thr0      velocity threshold, REF_THR0 * sqrt(W*H / (1600*1200)) * thr0_mult  (px/s)
  gain      I-VAT adaptive-threshold gain
  min_len   minimum fixation duration (s)
  ang_thr   angle threshold (deg) for merging neighboring fixations
  time_thr  time threshold (s) for merging neighboring fixations
  window    41 samples (fixed)
DEFAULT is the Neon default (gain 0.6 etc., as used for the earlier "default" rows).

The detector resamples gaze linearly to 200 Hz itself, so a path with NaN (missing) frames is fine: those frames are
dropped and the gaps interpolated. Its events are turned into per-frame labels on the clip's frame grid (frame t is
in a fixation when its time t / FPS lies inside a detected fixation), so predicted and ground-truth fixations
follow the same convention (data.label_events).
"""

import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import data

sys.path.insert(0, os.environ.get("FIXATION_SRC", str(data.ROOT / "fixation" / "src")))
from pupil_labs.rec_export.explib.fixation_detector import neon  # noqa: E402
from pupil_labs.rec_export.explib.fixation_detector import optic_flow_correction as OFC  # noqa: E402

logging.getLogger("pupil_labs").setLevel(logging.WARNING)

REF_W, REF_H, REF_THR0, REF_FOCAL = 1600, 1200, 610.0, 891.0
WINDOW = 41
DEFAULT = dict(thr0_mult=1.0, gain=0.6, min_len=0.07, ang_thr=2.0, time_thr=0.02)
PARAMS = ["thr0_mult", "gain", "min_len", "ang_thr", "time_thr"]

class ShortPath(ValueError):
    """The path's valid gaze spans too little time for the detector."""


_FLOW = {}  # detector run id -> OpticFlow; the detector asks for the flow by "folder" name


def _flow_lookup(folder, *a, **k):
    return _FLOW[Path(folder).name]


neon.optic_flow_correction.load_optic_flow_vectors = _flow_lookup


def detect_labels(gaze_px, w, h, flow, setting, run_id="run"):
    """Per-frame fixation labels (T,) int8 for a gaze path (T, 2) in frame px (NaN = missing)."""
    T = len(gaze_px)
    labels = np.zeros(T, np.int8)
    ok = np.isfinite(gaze_px).all(1)
    if ok.sum() < 2:
        return labels
    t_all = np.arange(T) / data.FPS
    t, g = t_all[ok], gaze_px[ok].astype(np.float32)
    if (t[-1] - t[0]) * 200.0 + 1 < 11:  # too short for the detector's 11-sample smoothing at 200 Hz
        raise ShortPath(f"{run_id}: valid gaze spans {t[-1] - t[0]:.3f} s")
    s = np.sqrt(w * h / (REF_W * REF_H))
    params = neon.Params_I_VAT(thr0=REF_THR0 * s * setting["thr0_mult"], gain=setting["gain"], window_size=WINDOW,
                               ang_thr=setting["ang_thr"], time_thr=setting["time_thr"], min_len=setting["min_len"])
    cam = np.array([[REF_FOCAL * s, 0, w / 2], [0, REF_FOCAL * s, h / 2], [0, 0, 1]])
    gn = cv2.undistortPoints(g.reshape(-1, 1, 2), cam, None).reshape(-1, 2).astype(np.float32)
    _FLOW[run_id] = flow
    try:
        _, events = neon.detect_fixations_neon(run_id, output_timestamps=False, use_cached_optic_flow=True,
                                               params=params, gaze_data=(t, t, g, gn))
    finally:
        _FLOW.pop(run_id, None)
    ev = pd.DataFrame(events)
    if len(ev):
        for a, b in ev.query("label == 'fixation'")[["start_t", "end_t"]].to_numpy(float):
            labels[(t_all >= a - 1e-9) & (t_all <= b + 1e-9)] = 1
    return labels
