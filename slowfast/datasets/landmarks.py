#!/usr/bin/env python3
"""Per-frame landmark masks for GLC's landmark input (FACE_INPUT): RetinaFace face landmarks (GAZELLE.FACE_DIR) and
V-HPOT hand keypoints (GAZELLE.HAND_DIR), drawn into one integer mask per frame.

Ids (fixed, whichever sources are on):
  0      background
  1-5    face: right eye, left eye, nose, mouth right, mouth left (the face's own right/left)
  6-11   left hand:  wrist, thumb, index, middle, ring, little finger (V-HPOT's H2O keypoint order, 4 points per finger)
  12-17  right hand: same parts
num_ids(cfg) = 5 without hands, 17 with (the model's one-hot width), so face-only checkpoints are unchanged.

Sources, one row per index frame row (the GLC index the dataset reads, v1 or dataset_v2):
  FACE_DIR/<split>.npz  runs/retinaface/rf_index.py: ptr, pts (normalized x / width, y / height), score
  HAND_DIR/<split>.npz  runs/vhpot/vh_index.py: found, hand (P left, P right), kpts (42, 2) normalized like the
                        faces (left hand 0-20, right 21-41), conf (42,) heatmap peaks
A face is drawn when its score >= FACE_MIN_SCORE; a hand when its presence >= HAND_MIN_PROB, and of it only the
keypoints with conf >= HAND_MIN_CONF. One pixel per point; hands first, then faces (highest score last), so a face
point wins a shared pixel.

The mask follows spatial_sampling's scale / crop / flip (the `record` it fills). On a horizontal flip the face's
right/left ids swap (so they keep their meaning) and so do the hands: a flipped left hand looks like a right hand.
"""
import os

import numpy as np

N_FACE = 5
HAND_PARTS = ("wrist", "thumb", "index", "middle", "ring", "little")
LEFT0, RIGHT0 = N_FACE + 1, N_FACE + 1 + len(HAND_PARTS)  # first id of each hand: 6, 12
PART_OF_KPT = np.array([0] + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4, np.uint8)  # 21 keypoints -> part
FACE_IDS = np.arange(1, N_FACE + 1, dtype=np.uint8)
HAND_IDS = (LEFT0 + PART_OF_KPT, RIGHT0 + PART_OF_KPT)  # (left, right) id per keypoint

# id -> id after a horizontal flip
FLIP = np.arange(RIGHT0 + len(HAND_PARTS), dtype=np.uint8)
FLIP[1:N_FACE + 1] = [2, 1, 3, 5, 4]  # right <-> left eye, mouth right <-> mouth left
FLIP[LEFT0:RIGHT0] = np.arange(RIGHT0, RIGHT0 + len(HAND_PARTS))
FLIP[RIGHT0:] = np.arange(LEFT0, RIGHT0)


def num_ids(cfg):
    """Non-background ids the mask can hold: the width of the model's one-hot landmark input."""
    return RIGHT0 + len(HAND_PARTS) - 1 if cfg.GAZELLE.HAND_DIR else N_FACE


def mask_size(cfg):
    return cfg.GAZELLE.FACE_MASK_SIZE or cfg.DATA.HEATMAP_SIZE


class Landmarks:
    """Face and hand landmarks of one split's index frame rows; draw() makes the masks."""

    def __init__(self, cfg, split_name, n_rows):
        g = cfg.GAZELLE
        self.size = mask_size(cfg)
        self.faces = self.hands = None
        if g.FACE_DIR:
            p = os.path.join(g.FACE_DIR, f"{split_name}.npz")
            f = np.load(p)
            assert len(f["ptr"]) == n_rows + 1, f"{p} does not match the index"
            self.faces = (f["ptr"], f["pts"], f["score"], f["score"] >= g.FACE_MIN_SCORE)
        if g.HAND_DIR:
            p = os.path.join(g.HAND_DIR, f"{split_name}.npz")
            f = np.load(p)
            assert len(f["found"]) == n_rows, f"{p} does not match the index"
            on = (f["hand"].astype(np.float32) >= g.HAND_MIN_PROB) & f["found"][:, None]  # (N, 2) left, right
            kp_on = f["conf"].astype(np.float32).reshape(-1, 2, 21) >= g.HAND_MIN_CONF  # (N, 2, 21)
            self.hands = (on, kp_on, f["kpts"].astype(np.float32).reshape(-1, 2, 21, 2),
                          f["hand"].astype(np.float32))

    def draw(self, idx, record):
        """(T, S, S) uint8 masks of frame rows idx, moved like the frames by spatial_sampling (record)."""
        mask = np.zeros((len(idx), self.size, self.size), np.uint8)
        (h, w), (y0, x0), crop = record["hw"], record["offset"], record["size"]
        flip = record.get("flip", False)

        def put(t, pts, ids):  # pts (K, 2) normalized x / width, y / height of the frame
            u = (pts[:, 0] * w - x0) / crop  # -> crop coords in [0, 1)
            v = (pts[:, 1] * h - y0) / crop
            if flip:
                u, ids = 1 - u, FLIP[ids]
            ok = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
            mask[t, (v[ok] * self.size).astype(int), (u[ok] * self.size).astype(int)] = ids[ok]

        for t, i in enumerate(idx):
            if self.hands is not None:
                on, kp_on, kpts, prob = self.hands
                for side in np.argsort(prob[i], kind="stable"):  # more confident hand drawn last
                    if on[i, side]:
                        k = kp_on[i, side]
                        put(t, kpts[i, side][k], HAND_IDS[side][k])
            if self.faces is not None:
                ptr, pts, score, keep = self.faces
                sel = np.arange(ptr[i], ptr[i + 1])
                sel = sel[keep[sel]]
                for j in sel[np.argsort(score[sel], kind="stable")]:  # highest score drawn last
                    put(t, pts[j], FACE_IDS)
        return mask


def build(cfg, split_name, n_rows):
    """Landmarks for the split, or None when neither GAZELLE.FACE_DIR nor GAZELLE.HAND_DIR is set."""
    if not (cfg.GAZELLE.FACE_DIR or cfg.GAZELLE.HAND_DIR):
        return None
    return Landmarks(cfg, split_name, n_rows)
