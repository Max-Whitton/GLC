#!/usr/bin/env python3
"""
Gaze paths of a GLC checkpoint on dataset_v2 utterance clips, for gaze_eval (split names v2_<split>).

Each clip is predicted from exactly its training window (dataset_v2/index_glc, GAZELLE.UTTERANCES): every 8th
source-video frame from the clip's first frame, rounded up to an even count. Only those sampled frames get a
prediction (glc-paths-sampled-frames rule); frames in between are linearly interpolated and frames after the last
sampled one held constant. The round-up frame past the clip's end is model input only. Preprocessing is the val
path of slowfast/datasets/gazelle_utt.py (reduced JPEG decode, short side to TEST_CROP_SIZE, center crop).

With SPEECH.ENABLE (run with PYTHONPATH=GLC_vjepa21_speech) each window gets its own utterance embedding
(SPEECH.DIR/embeddings.npy + clip_ids.npy), as in training.

Output, as tools/glc_gazelle_paths.py: OUT/{com,peak,sample}/part_*.npz, clip id -> (K, T, 2) reference pixels
(frame diagonal 800), T = the clip's frame span (gaze_eval.data.load_v2_clips); then OUT/DONE.

  PYTHONPATH=<code> python tools/glc_v2_paths.py --cfg CFG --ckpt CKPT --split val_kid --out OUT
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glc_gazelle_paths import crop_geometry, heatmap_paths, imread_flag  # noqa: E402

import slowfast.utils.checkpoint as cu  # noqa: E402
from slowfast.config.defaults import get_cfg  # noqa: E402
from slowfast.datasets import utils  # noqa: E402
from slowfast.models import build_model  # noqa: E402
from slowfast.utils.utils import frame_softmax  # noqa: E402

REF_DIAG = 800.0
PART = 200


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfg", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", required=True, help="dataset_v2 split: val_chunk, val_kid, val_exp")
    p.add_argument("--out", required=True)
    p.add_argument("--frames-per-batch", type=int, default=128)
    p.add_argument("--num-samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("opts", nargs=argparse.REMAINDER)
    a = p.parse_args()

    cfg = get_cfg()
    cfg.merge_from_file(a.cfg)
    cfg.merge_from_list(a.opts)
    cfg.NUM_GPUS = 1
    assert cfg.GAZELLE.UTTERANCES, "cfg must be a GAZELLE.UTTERANCES config"
    d = dict(np.load(os.path.join(cfg.GAZELLE.INDEX_DIR, f"{a.split}.npz")))
    frames_dir = cfg.GAZELLE.FRAMES_DIR
    size = cfg.DATA.TEST_CROP_SIZE
    min_side = max(cfg.DATA.TRAIN_JITTER_SCALES[1], size)
    n_win = len(d["win_len"])

    speech = None
    if "SPEECH" in cfg and cfg.SPEECH.ENABLE:
        emb = torch.from_numpy(np.load(os.path.join(cfg.SPEECH.DIR, "embeddings.npy")).astype(np.float32))
        row = {c: i for i, c in enumerate(np.load(os.path.join(cfg.SPEECH.DIR, "clip_ids.npy")))}
        speech = emb[np.array([row[c] for c in d["win_clip"]])]
        print(f"[speech] {cfg.SPEECH.DIR}: one embedding per window", flush=True)

    model = build_model(cfg)
    cu.load_checkpoint(a.ckpt, model, data_parallel=False)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model_state"]
    ck = {k[7:] if k.startswith("module.") else k for k in ck}
    mk = set(model.state_dict())
    if mk != ck:
        raise SystemExit(f"checkpoint/model mismatch: missing {sorted(mk - ck)[:5]}, unexpected {sorted(ck - mk)[:5]}")
    model.eval()

    files = {}

    def read(w):
        tar = os.path.join(frames_dir, str(d["tar_path"][d["win_tar"][w]]))
        f = files.get(tar) or files.setdefault(tar, open(tar, "rb"))
        h, wd = d["tar_hw"][d["win_tar"][w]]
        flag = imread_flag(h, wd, min_side)
        a0, n = d["win_start"][w], d["win_len"][w]
        imgs = []
        for i in range(a0, a0 + n):
            f.seek(int(d["offset"][i]))
            imgs.append(cv2.imdecode(np.frombuffer(f.read(int(d["nbytes"][i])), np.uint8), flag)[:, :, ::-1])
        x = utils.tensor_normalize(torch.as_tensor(np.stack(imgs)), cfg.DATA.MEAN, cfg.DATA.STD)
        x, _ = utils.spatial_sampling(x.permute(3, 0, 1, 2), gaze_loc=np.zeros((n, 3)), spatial_idx=1,
                                      min_scale=size, max_scale=size, crop_size=size,
                                      random_horizontal_flip=False, inverse_uniform_sampling=False)
        return x

    # forward passes: windows of one length together
    heat = {}
    with torch.no_grad():
        for T in np.unique(d["win_len"]):
            ids = np.flatnonzero(d["win_len"] == T)
            bs = max(1, a.frames_per_batch // int(T))
            for b0 in range(0, len(ids), bs):
                ws = ids[b0:b0 + bs]
                inputs = [t.cuda(non_blocking=True) for t in utils.pack_pathway_output(cfg, torch.stack([read(w) for w in ws]))]
                if speech is not None:
                    inputs.append(speech[ws].cuda())
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.TRAIN.MIXED_PRECISION):
                    pr = model(inputs)
                if cfg.FIX_HEAD.ENABLE:
                    pr = pr[0]
                hm = frame_softmax(pr.float(), temperature=2)[:, 0].cpu().numpy()  # B, T, H, W
                for w, h in zip(ws, hm):
                    heat[int(w)] = h
            print(f"  length {T}: {len(ids)} windows", flush=True)

    # paths on each clip's frame grid (t = frame_num - first frame of the clip)
    import json
    clips = {c["clip_id"]: c for c in map(json.loads, (l.rstrip().rstrip(",") for l in open(
        f"/work2/11913/maxwh/stampede3/dataset_v2/{a.split}.json") if l.startswith("{")))}
    out = {k: Path(a.out) / k for k in ("com", "peak", "sample")}
    for o in out.values():
        o.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    gen, part = {k: {} for k in out}, 0
    for w in range(n_win):
        c = clips[str(d["win_clip"][w])]
        fn = [f["frame_num"] for f in c["frames"]]
        first, T = min(fn), max(fn) - min(fn) + 1
        a0, n = d["win_start"][w], d["win_len"][w]
        t = d["frame_num"][a0:a0 + n].astype(int) - first
        hm = np.full((T,) + heat[w].shape[1:], np.nan)
        inside = (t >= 0) & (t < T)
        hm[t[inside]] = heat[w][inside]
        h, wd = (int(v) for v in d["tar_hw"][d["win_tar"][w]])
        x0, y0, cw, ch = crop_geometry(h, wd, size)
        scale = REF_DIAG / np.hypot(wd, h)
        for k, path in zip(("com", "peak", "sample"), heatmap_paths(hm, rng, a.num_samples)):
            gen[k][c["clip_id"]] = (np.stack([x0 + path[..., 0] * cw, y0 + path[..., 1] * ch], -1) * scale).astype(np.float32)
        if len(gen["com"]) == PART or w == n_win - 1:
            for k, o in out.items():
                np.savez_compressed(o / f"part_{part:04d}.npz", **gen[k])
            gen, part = {k: {} for k in out}, part + 1
    (Path(a.out) / "DONE").write_text(f"{n_win} clips\n")
    print(f"[done] {n_win} clips -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
