"""Prediction files: a directory of part_*.npz (or one .npz), each mapping clip id -> (K, T, 2) float gaze in
reference pixels (frame diagonal 800), K sampled paths (K = 1 for a deterministic model), T frames on the clip's
frame grid; NaN = no prediction for that frame. This is what GazeFlow's sample_gazelle.py and GLC's
glc_gazelle_paths.py write.

Sparse models (every Nth frame): `every=N` keeps only frames offset, offset + N, offset + 2N, ... of each clip
(default offset 0, i.e. frames 0, 8, 16, ... for N = 8) and linearly interpolates every other frame between them,
holding the first/last kept value before/after them; kept frames that are NaN are skipped. Use it for an 8x8 model
whose file has a prediction on every frame (e.g. GLC's tiled paths) or only on its sampled frames (NaN elsewhere).
Without `every` the paths are used exactly as stored.

Method specs, as the --pred options take them:
  name=path                 as stored (or with the command's --every / --offset)
  name=path,every=8         this method only: keep every 8th frame and interpolate
  name=path,every=8,offset=4
  human                     the ground-truth gaze itself (K = 1; never resampled)
Running the detector on `human` shows how well the detector with a given setting reproduces the ground-truth
fixation labels.
"""

from pathlib import Path

import numpy as np


def load(path):
    p = Path(path)
    files = sorted(p.glob("*.npz")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f"no .npz predictions in {p}")
    out = {}
    for f in files:
        z = np.load(f)
        out.update({k: z[k] for k in z.files})
    return out


def human(clips):
    return {c["id"]: c["gaze_ref"][None] for c in clips}


def keep_every(path, every, offset=0):
    """(K, T, 2) -> same shape, with only frames offset::every kept and the rest linearly interpolated."""
    path = np.asarray(path, dtype=np.float64)
    K, T, _ = path.shape
    t = np.arange(T)
    keep = np.zeros(T, bool)
    keep[offset::every] = True
    out = np.full_like(path, np.nan)
    for k in range(K):
        ok = keep & np.isfinite(path[k]).all(1)
        if ok.any():
            for d in range(2):
                out[k, :, d] = np.interp(t, t[ok], path[k, ok, d])
    return out


def parse_spec(spec, every=None, offset=0):
    """'name=path[,every=N[,offset=M]]' -> (name, path, every, offset); command-level every/offset as defaults."""
    name, rest = spec.split("=", 1) if "=" in spec else (spec, None)
    if rest is None:
        return name, None, None, 0
    path, *opts = rest.split(",")
    o = dict(x.split("=", 1) for x in opts)
    unknown = set(o) - {"every", "offset"}
    if unknown:
        raise SystemExit(f"{spec}: unknown option(s) {sorted(unknown)} (known: every, offset)")
    return name, path, int(o["every"]) if "every" in o else every, int(o.get("offset", offset))


def parse_specs(specs, clips, every=None, offset=0):
    """Method specs -> ({name: {clip id: (K, T, 2)}}, {name: description of the frames used})."""
    out, info = {}, {}
    for s in specs:
        name, path, ev, off = parse_spec(s, every, offset)
        if path is None:
            if name != "human":
                raise SystemExit(f"{s}: expected name=path (or `human`)")
            out[name], info[name] = human(clips), "ground-truth gaze"
            continue
        paths = load(path)
        if ev and ev > 1:
            paths = {k: keep_every(v, ev, off) for k, v in paths.items()}
            info[name] = f"every {ev}th frame from {off}, linearly interpolated"
        else:
            info[name] = "as stored"
        out[name] = paths
    return out, info
