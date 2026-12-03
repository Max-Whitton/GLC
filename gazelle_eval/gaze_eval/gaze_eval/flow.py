"""Scene-camera optic flow per clip, which the Neon detector uses to correct gaze velocity for head motion.

Same computation as fixation/scripts/gazeflow_gt_fixations.py: Lucas-Kanade on a grid between consecutive
grayscale frames, the grid mean in px/s, at t = i / FPS for the step from frame i-1 to i. A frame without an
image reuses the previous one (the first existing image at the start). Cached as one npz per clip:
<cache>/optic_flow/<split>/<clip id>.npz (ts, x, y).
"""

from pathlib import Path

import cv2
import numpy as np

from . import data
from .detect import OFC


def clip_flow(frames, paths):
    """OpticFlow for one clip, or None if none of its frames has an image."""
    imgs = [frames.read_bytes(p) if p is not None else None for p in paths]
    first = next((b for b in imgs if b is not None), None)
    if first is None:
        return None
    flow, ts, previous = [], [], None
    for i, b in enumerate(imgs):
        current = cv2.imdecode(np.frombuffer(b if b is not None else first, np.uint8), cv2.IMREAD_GRAYSCALE) \
            if (b is not None or previous is None) else previous
        if previous is not None:
            delta, _, _ = OFC.calc_grid_optic_flow_LK(previous, current)
            flow.append(np.nanmean(delta, axis=(0, 1)))
            ts.append(i / data.FPS)
        previous = current
    if not flow:  # one-frame clip
        return OFC.OpticFlow(ts=np.zeros(0), x=np.zeros(0, np.float32), y=np.zeros(0, np.float32))
    flow = np.stack(flow) * data.FPS  # px/frame -> px/s
    return OFC.OpticFlow(ts=np.asarray(ts), x=flow[:, 0].astype(np.float32), y=flow[:, 1].astype(np.float32))


def flow_path(cache, split, clip_id):
    return Path(cache) / "optic_flow" / split / f"{clip_id}.npz"


def load_flow(cache, split, clip_id):
    f = flow_path(cache, split, clip_id)
    if not f.exists():
        return None
    z = np.load(f)
    return OFC.OpticFlow(ts=z["ts"], x=z["x"], y=z["y"])


def compute_tar(task):
    """Compute and cache the flow of a list of clips of one tar; returns (clip id, status) rows."""
    gazelle_root, cache, split, tar, clips = task
    path = Path(gazelle_root) / tar
    if not path.exists():
        return [(c["id"], "no tar") for c in clips]
    frames, rows = data.TarFrames(path), []
    try:
        for c in clips:
            out = flow_path(cache, split, c["id"])
            if out.exists():
                rows.append((c["id"], "ok"))
                continue
            f = clip_flow(frames, c["frame_paths"])
            if f is None:
                rows.append((c["id"], "no images"))
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, ts=f.ts, x=f.x, y=f.y)
            tmp.replace(out)
            rows.append((c["id"], "ok"))
    finally:
        frames.close()
    return rows
