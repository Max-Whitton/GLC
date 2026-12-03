"""Gazelle clips and ground truth, read from the data_jsons annotation files.

Source of truth: ``data_jsons/<split>.json`` (default ``/work2/11913/maxwh/stampede3/data_jsons``). Each record
is one annotation chunk with per-frame ``gaze_x``/``gaze_y`` (raw annotation pixels), ``fixation`` (1/0) and
``fixation_source``. Frames (JPEGs) come from the per-subject tars under ``gazelle/frames``.

Clips are cut exactly as GazeFlow's loader (``GazeFlow/src/gazeflow/gazelle.py``) cuts them, so clip ids and frame
grids match the prediction files GazeFlow and ``glc_gazelle_paths.py`` write:
  - a chunk is split where more than MAX_GAP frame numbers are skipped; pieces shorter than MIN_FRAMES are dropped
  - id: ``e<expt><subject dir>-t<trial>-c<chunk>-p<piece>``; frame t of a clip is frame_num - first frame_num
  - inside a clip, skipped frames have no image path (None), NaN gaze and an unknown (-1) fixation label

Ground-truth gaze, for the dynamics metrics, gets GazeFlow's fixes (user decisions, 2026-11-04), all turning bad
gaze into NaN: 1280x720 subjects record gaze in 640x480 space (rescaled to the frame); gaze outside the frame is
missing; the (1, 1) sentinel and runs of >= FROZEN_RUN identical annotated gaze values are missing. It is reported
in reference pixels: one factor per subject so the frame diagonal is 800 px (that of 640x480).

Ground-truth fixations come straight from the ``fixation`` labels, NOT from a detector run on the gaze. They are
used as given on every annotated frame, including frames whose gaze the fixes above turn into NaN.
"""

import json
import math
import re
import struct
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path("/work2/11913/maxwh/stampede3")
DATA_JSONS = ROOT / "data_jsons"
GAZELLE = ROOT / "gazelle"  # frames/<experiment>/<subject>.tar

FPS = 30.0  # clip frame grid: frame t is at t / FPS s
REF_DIAG = 800.0
MAX_GAP = 3
MIN_FRAMES = 16
FROZEN_RUN = 10
GAZE_SPACE = {(1280, 720): (640, 480)}  # frame size -> space the annotations are in


def ref_scale(w, h):
    """Frame pixels -> reference pixels (frame diagonal 800)."""
    return REF_DIAG / math.hypot(w, h)


def subject_tar(rec):
    expt, subj = re.match(r".*\\(experiment_\d+)\\included\\(__[^\\]+)$", rec["subject_dir"]).groups()
    return f"frames/{expt}/{subj}.tar"


def jpeg_size(b):
    i = 2
    while i < len(b):
        if b[i] != 0xFF:
            i += 1
            continue
        if b[i + 1] in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h, w = struct.unpack(">HH", b[i + 5:i + 9])
            return w, h
        i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
    raise ValueError("no JPEG frame header found")


class TarFrames:
    """Random access to one subject tar's JPEGs by their in-tar path."""

    def __init__(self, path):
        self.tf = tarfile.open(path)
        self.members = {m.name: m for m in self.tf.getmembers() if m.isfile()}

    def read_bytes(self, name):
        m = self.members.get(name)
        return None if m is None else self.tf.extractfile(m).read()

    def close(self):
        self.tf.close()


def tar_frame_size(path):
    with tarfile.open(path) as tf:
        m = next(m for m in tf if m.isfile())
        return jpeg_size(tf.extractfile(m).read())


def frame_sizes(tars, gazelle_root=GAZELLE, cache=None):
    """{tar: (w, h) or None if the tar is missing}; cached in a json file when `cache` is given."""
    known = json.load(open(cache)) if cache and Path(cache).exists() else {}
    for t in tars:
        if t not in known:
            p = Path(gazelle_root) / t
            known[t] = list(tar_frame_size(p)) if p.exists() else None
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        json.dump(known, open(cache, "w"), indent=0)
    return {t: (tuple(known[t]) if known[t] else None) for t in tars}


def frozen_mask(xy):
    """(N, 2) gaze of consecutive annotated frames, NaN = missing -> True where frozen."""
    frozen = (xy == 1).all(axis=1)
    same = (xy[1:] == xy[:-1]).all(axis=1)
    d = np.diff(np.concatenate([[0], same.astype(int), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a + 1 >= FROZEN_RUN:
            frozen[a:b + 1] = True
    return frozen


def to_reference(gaze, w, h):
    """Raw annotation gaze of a w x h subject -> reference pixels, NaN outside the frame."""
    gw, gh = GAZE_SPACE.get((w, h), (w, h))
    g = gaze * np.array([w / gw, h / gh])
    outside = (g[:, 0] < 0) | (g[:, 0] > w) | (g[:, 1] < 0) | (g[:, 1] > h)
    g[outside] = np.nan
    return g * ref_scale(w, h)


V2_ROOT = ROOT / "dataset_v2"  # split names "v2_<split>": dataset_v2/<split>.json utterance clips


def load_v2_clips(split, gazelle_root=GAZELLE, size_cache=None):
    """dataset_v2 utterance clips (split "v2_val_kid" etc.), same record format as load_clips. A clip is the
    utterance's frame span, frame_num first..last (no cutting at gaps, no minimum length; frames the span skips get
    no image, NaN gaze and label -1); id = dataset_v2 clip_id; gaze cleaned as in load_clips (frozen runs within
    the clip)."""
    records = json.load(open(V2_ROOT / f"{split[3:]}.json"))
    sizes = frame_sizes(sorted({r["tar"] for r in records}), gazelle_root, size_cache)
    clips = []
    for rec in records:
        tar, frames = rec["tar"], rec["frames"]
        wh = sizes[tar]
        fn = np.array([f["frame_num"] for f in frames])
        xy = np.array([(f["gaze_x"], f["gaze_y"]) if f["gaze_x"] is not None and f["gaze_y"] is not None
                       else (np.nan, np.nan) for f in frames], dtype=np.float64)
        xy[frozen_mask(xy)] = np.nan
        first, T = fn.min(), fn.max() - fn.min() + 1
        paths, gaze, fix = [None] * T, np.full((T, 2), np.nan), np.full(T, -1, np.int8)
        for i, f in enumerate(frames):
            t = fn[i] - first
            paths[t] = f["frame_path"].replace("\\", "/")
            gaze[t] = xy[i]
            fix[t] = -1 if f.get("fixation") is None else int(f["fixation"])
        clips.append({
            "id": rec["clip_id"], "tar": tar, "expt_id": rec["expt_id"], "source": frames[0].get("fixation_source"),
            "ref_type": rec.get("ref_type"),
            "w": wh[0] if wh else None, "h": wh[1] if wh else None, "frame_paths": paths,
            "gaze_ref": to_reference(gaze, *wh) if wh else gaze, "fix": fix,
        })
    return clips


def load_clips(split, data_root=DATA_JSONS, gazelle_root=GAZELLE, size_cache=None):
    """Clip records of a split, in file order. Each is a dict:
      id, tar, expt_id, source (fixation_source of the chunk), w, h (None if the tar is missing),
      frame_paths (T,) in-tar paths or None, gaze_ref (T, 2) cleaned ground-truth gaze in reference px (NaN = missing),
      fix (T,) int8 fixation label: 1, 0, or -1 for frames the chunk skips.
    """
    if split.startswith("v2_"):
        return load_v2_clips(split, gazelle_root, size_cache)
    records = json.load(open(Path(data_root) / f"{split}.json"))
    sizes = frame_sizes(sorted({subject_tar(r) for r in records}), gazelle_root, size_cache)
    clips = []
    for rec in records:
        tar = subject_tar(rec)
        wh = sizes[tar]
        frames = rec["frames"]
        fn = np.array([f["frame_num"] for f in frames])
        xy = np.array([(f["gaze_x"], f["gaze_y"]) if f["gaze_x"] is not None and f["gaze_y"] is not None
                       else (np.nan, np.nan) for f in frames], dtype=np.float64)
        xy[frozen_mask(xy)] = np.nan
        cuts = np.flatnonzero(np.diff(fn) - 1 > MAX_GAP) + 1
        for piece, idx in enumerate(np.split(np.arange(len(frames)), cuts)):
            if len(idx) < MIN_FRAMES:
                continue
            first, T = fn[idx[0]], fn[idx[-1]] - fn[idx[0]] + 1
            paths, gaze, fix = [None] * T, np.full((T, 2), np.nan), np.full(T, -1, np.int8)
            for i in idx:
                t = fn[i] - first
                paths[t] = frames[i]["frame_path"].replace("\\", "/")
                gaze[t] = xy[i]
                fix[t] = int(frames[i]["fixation"])
            clips.append({
                "id": f"e{rec['expt_id']}{Path(tar).stem}-t{rec['trial_id']}-c{rec['chunk_id']}-p{piece}",
                "tar": tar, "expt_id": rec["expt_id"], "source": frames[idx[0]].get("fixation_source"),
                "w": wh[0] if wh else None, "h": wh[1] if wh else None, "frame_paths": paths,
                "gaze_ref": to_reference(gaze, *wh) if wh else gaze, "fix": fix,
            })
    return clips


def fill_unknown(labels):
    """Unknown (-1) frames, i.e. frames the annotation skips (at most MAX_GAP in a row inside a clip), take the
    label on both sides when the two sides agree, else 0: a fixation continues through a short annotation gap
    but never starts or ends inside one."""
    a = labels.astype(np.int8).copy()
    unk = np.flatnonzero(a < 0)
    if len(unk) == 0:
        return a
    known = np.flatnonzero(a >= 0)
    if len(known) == 0:
        return np.zeros_like(a)
    prev = a[known[np.clip(np.searchsorted(known, unk) - 1, 0, None)]]
    nxt = a[known[np.clip(np.searchsorted(known, unk), None, len(known) - 1)]]
    a[unk] = np.where(prev == nxt, prev, 0)
    return a


def label_events(labels, fps=FPS):
    """Per-frame 0/1 labels -> fixation events (n, 2) in s: [first frame, last frame + 1) / fps."""
    x = np.diff(np.concatenate([[0], (np.asarray(labels) == 1).astype(np.int8), [0]]))
    return np.stack([np.flatnonzero(x == 1), np.flatnonzero(x == -1)], 1).astype(float).reshape(-1, 2) / fps
