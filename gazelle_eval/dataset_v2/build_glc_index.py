#!/usr/bin/env python3
"""
Build the GLC training index for dataset_v2 (one window per utterance clip), read by
GLC_vjepa21/slowfast/datasets/gazelle_utt.py when GAZELLE.UTTERANCES is on.

Window rule (user decisions, 2026-11-30):
- Sample every 8th frame of the source video from the clip's first frame: f0, f0+8, ... <= f_last,
  i.e. ceil(span / 8) frames, with no cap (long clips give long windows).
- If that count is odd, add the next stride-8 frame after the clip from the source video
  (f0 + 8k); if the tar has no such frame, put f0 - 8 in front instead. That extra frame
  (extra=1) is trained on when it has gaze (user, 2026-11-30) but never scored.
- A sampled frame counts (use=1) only if it lies in [f0, f_last], is one of the clip's
  annotated frames, and has gaze.

Gaze and Neon fixation labels come from the v1 GLC index (gazelle/index_fix720 +
gazelle/fixation_labels_neon), looked up by (tar, frame_num), so the 720p gaze correction is
the same as in v1 training. Frames absent from the v1 index (null gaze, unbridged gaps) get
NaN gaze and fixation label -1. JPEG byte ranges come from gazelle/index/tars. A sampled frame
whose image is not in the tar is replaced by the tar's nearest frame (masked).

Output (<out>/<split>.npz): tar_path, tar_hw, win_tar, win_start, win_len, win_clip,
frame_num, offset, nbytes, gaze (normalized x, y), fix (Neon: 1/0/-1), fix_evalgt
(data_jsons `fixation`, -1 if none), use (bool, utterance frame with gaze: scored and trained on),
in_span (in the utterance span, image in tar), extra (round-up frame, image in tar).

    python build_glc_index.py [--out index_glc]
"""
import argparse
import json
import os

import numpy as np

ROOT = "/work2/11913/maxwh/stampede3"
SPLITS = ["train", "val_chunk", "val_kid", "val_exp"]
STRIDE = 8


def load_v1(index_dir, fix_dir):
    """(tar rel path) -> (sorted frame_num, gaze, fix)."""
    per_tar = {}
    for s in SPLITS:
        d = dict(np.load(os.path.join(index_dir, f"{s}.npz")))  # npz members re-read on every access
        fix = np.load(os.path.join(fix_dir, f"{s}.npy"))
        tar_of_frame = np.repeat(d["seg_tar"], d["seg_len"])
        assert len(tar_of_frame) == len(d["frame_num"]) == len(fix)
        for ti, tp in enumerate(d["tar_path"]):
            m = tar_of_frame == ti
            if m.any():
                per_tar.setdefault(str(tp), []).append((d["frame_num"][m], d["gaze"][m], fix[m]))
    out = {}
    for tp, parts in per_tar.items():
        fn = np.concatenate([p[0] for p in parts])
        g = np.concatenate([p[1] for p in parts])
        fx = np.concatenate([p[2] for p in parts])
        o = np.argsort(fn, kind="stable")
        fn, g, fx = fn[o], g[o], fx[o]
        keep = np.r_[True, fn[1:] != fn[:-1]]
        out[tp] = (fn[keep], g[keep], fx[keep])
    return out


def build(split, v2_dir, v1, tars_dir):
    clips = json.load(open(os.path.join(v2_dir, f"{split}.json")))
    tar_names = sorted({c["tar"].split("/", 1)[1] for c in clips})
    tar_id = {t: i for i, t in enumerate(tar_names)}
    tar_idx = {}
    for t in tar_names:
        expt, subj = t.split("/")
        z = np.load(os.path.join(tars_dir, expt.split("_", 1)[1], subj[:-4] + ".npz"))
        tar_idx[t] = (z["frame_num"], z["offset"], z["nbytes"], int(z["height"]), int(z["width"]))

    W = dict(tar=[], start=[], len=[], clip=[])
    F = dict(frame_num=[], offset=[], nbytes=[], gaze=[], fix=[], fix_evalgt=[], use=[], in_span=[], extra=[])
    st = dict(clips=0, frames=0, used=0, extra_after=0, extra_before=0, extra_nearest=0, substituted=0, no_v1=0)
    n_out = 0
    for c in clips:
        t = c["tar"].split("/", 1)[1]
        tfn, toff, tnb, _, _ = tar_idx[t]
        fr = c["frames"]
        clip_fn = np.array([f["frame_num"] for f in fr], np.int64)
        evalgt = {f["frame_num"]: (-1 if f.get("fixation") is None else int(f["fixation"])) for f in fr}
        f0, f1 = int(clip_fn.min()), int(clip_fn.max())
        k = (f1 - f0) // STRIDE + 1  # = ceil(span / 8)
        samp = list(f0 + STRIDE * np.arange(k))
        if k % 2:
            nxt, prv = f0 + STRIDE * k, f0 - STRIDE
            if np.isin(nxt, tfn):
                samp.append(nxt); st["extra_after"] += 1
            elif prv >= 0 and np.isin(prv, tfn):
                samp.insert(0, prv); st["extra_before"] += 1
            else:
                samp.append(nxt); st["extra_nearest"] += 1  # image replaced by the nearest one below
        samp = np.array(samp, np.int64)

        # Image byte ranges; frames not in the tar take the nearest frame's image.
        pos = np.clip(np.searchsorted(tfn, samp), 0, len(tfn) - 1)
        left = np.clip(pos - 1, 0, len(tfn) - 1)
        pos = np.where(np.abs(tfn[left] - samp) < np.abs(tfn[pos] - samp), left, pos)
        in_tar = tfn[pos] == samp
        st["substituted"] += int((~in_tar).sum())

        gaze = np.full((len(samp), 2), np.nan, np.float32)
        fix = np.full(len(samp), -1, np.int8)
        vfn, vg, vfx = v1.get(t, (np.zeros(0, np.int64), np.zeros((0, 2)), np.zeros(0)))
        if len(vfn):
            p = np.clip(np.searchsorted(vfn, samp), 0, len(vfn) - 1)
            hit = vfn[p] == samp
            gaze[hit] = vg[p[hit]]
            fix[hit] = vfx[p[hit]]
        else:
            st["no_v1"] += 1
        use = (samp >= f0) & (samp <= f1) & np.isin(samp, clip_fn) & np.isfinite(gaze[:, 0]) & in_tar
        in_span = (samp >= f0) & (samp <= f1) & in_tar
        extra = ((samp < f0) | (samp > f1)) & in_tar  # the round-up frame (trained on, never scored)
        fix[~(in_span | extra)] = -1
        ev = np.array([evalgt.get(int(f), -1) if u else -1 for f, u in zip(samp, use)], np.int8)

        W["tar"].append(tar_id[t]); W["start"].append(n_out); W["len"].append(len(samp)); W["clip"].append(c["clip_id"])
        F["frame_num"].append(samp); F["offset"].append(toff[pos]); F["nbytes"].append(tnb[pos])
        F["gaze"].append(gaze); F["fix"].append(fix); F["fix_evalgt"].append(ev); F["use"].append(use)
        F["in_span"].append(in_span); F["extra"].append(extra)
        n_out += len(samp)
        st["clips"] += 1; st["frames"] += len(samp); st["used"] += int(use.sum())

    lens = np.array(W["len"])
    st["win_len"] = dict(min=int(lens.min()), median=float(np.median(lens)), max=int(lens.max()),
                         odd=int((lens % 2).sum()))
    idx = dict(
        tar_path=np.array(tar_names), tar_hw=np.array([tar_idx[t][3:5] for t in tar_names], np.int32),
        win_tar=np.array(W["tar"], np.int32), win_start=np.array(W["start"], np.int64),
        win_len=np.array(W["len"], np.int32), win_clip=np.array(W["clip"]),
        frame_num=np.concatenate(F["frame_num"]).astype(np.int32), offset=np.concatenate(F["offset"]).astype(np.int64),
        nbytes=np.concatenate(F["nbytes"]).astype(np.int32), gaze=np.concatenate(F["gaze"]),
        fix=np.concatenate(F["fix"]), fix_evalgt=np.concatenate(F["fix_evalgt"]), use=np.concatenate(F["use"]),
        in_span=np.concatenate(F["in_span"]), extra=np.concatenate(F["extra"]),
    )
    return idx, st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--v2", default=f"{ROOT}/dataset_v2")
    p.add_argument("--v1-index", default=f"{ROOT}/gazelle/index_fix720")
    p.add_argument("--fix-labels", default=f"{ROOT}/gazelle/fixation_labels_neon")
    p.add_argument("--tars", default=f"{ROOT}/gazelle/index/tars")
    p.add_argument("--out", default=f"{ROOT}/dataset_v2/index_glc")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    v1 = load_v1(a.v1_index, a.fix_labels)
    print(f"v1 lookup: {len(v1)} tars")
    stats = {}
    for s in SPLITS:
        idx, st = build(s, a.v2, v1, a.tars)
        assert st["win_len"]["odd"] == 0
        np.savez(os.path.join(a.out, f"{s}.npz"), **idx)
        stats[s] = st
        print(s, json.dumps(st))
    json.dump(dict(frames_dir=f"{ROOT}/gazelle/frames", stride=STRIDE, v1_index=a.v1_index,
                   fix_labels=a.fix_labels, splits=stats), open(os.path.join(a.out, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
