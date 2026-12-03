"""Temporal-IoU F1 between ground-truth and predicted fixation events, and its AUC over IoU thresholds.

  temporal IoU  between ONE ground-truth and ONE predicted fixation: (time both are in that fixation) / (time
                either is). Never a union of several.
  matching      one-to-one: a (gt, pred) pair is a candidate when IoU > threshold; the matching takes as many
                candidates as possible with no fixation used twice (ties: higher total IoU). For thresholds >= 0.5
                every fixation has at most one candidate, so the matching is unique.
  P, R, F1      TP = matched pairs, P = TP / #pred, R = TP / #gt, pooled over all clips of the split.
  AUC           trapezoid area under F1 vs IoU threshold, divided by the threshold range (F1 = x at every
                threshold gives x).
  samples       a method with K sampled paths per clip (GazeFlow) is scored per sample; "mean" averages the
                per-sample pooled P/R/F1 over samples (the headline), "best" takes per clip the sample with the
                highest F1 at that threshold and pools those (an oracle upper bound, like ADE_best). K = 1: equal.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95


def iou_matrix(gt, pred):
    inter = np.clip(np.minimum(gt[:, None, 1], pred[None, :, 1]) - np.maximum(gt[:, None, 0], pred[None, :, 0]), 0, None)
    union = (gt[:, 1] - gt[:, 0])[:, None] + (pred[:, 1] - pred[:, 0])[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def n_matched(iou, thr):
    """Size of the largest one-to-one matching of pairs with IoU > thr (ties broken by total IoU)."""
    cand = iou > thr
    if not cand.any():
        return 0
    k = min(iou.shape)
    rows, cols = linear_sum_assignment(np.where(cand, 1 + iou / (k + 1), 0), maximize=True)
    return int(cand[rows, cols].sum())


def match_counts(gt, pred, thresholds):
    """TP at each threshold for one clip."""
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros(len(thresholds), int)
    iou = iou_matrix(gt, pred)
    return np.array([n_matched(iou, t) for t in thresholds])


def prf(tp, n_pred, n_gt):
    p, r = tp / np.maximum(n_pred, 1), tp / max(n_gt, 1)
    return p, r, np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)


def summarize(n_gt, tp, n_pred, thresholds):
    """n_gt (R,), tp (R, K, nthr), n_pred (R, K) -> dict of P/R/F1 (mean and best over samples) per threshold."""
    G = int(n_gt.sum())
    row = {"n_gt": G, "n_pred_mean": float(n_pred.sum(0).mean()), "samples": int(tp.shape[1])}
    for j, thr in enumerate(thresholds):
        p, r, f = prf(tp[:, :, j].sum(0), n_pred.sum(0), G)
        share = 2 * tp[:, :, j] / np.maximum(n_gt[:, None] + n_pred, 1)
        pick = share.argmax(1)
        rr = np.arange(len(pick))
        pb, rb, fb = prf(tp[rr, pick, j].sum(), n_pred[rr, pick].sum(), G)
        row.update({f"precision_{thr:g}": float(p.mean()), f"recall_{thr:g}": float(r.mean()),
                    f"f1_{thr:g}": float(f.mean()), f"f1_sd_{thr:g}": float(f.std()),
                    f"precision_best_{thr:g}": float(pb), f"recall_best_{thr:g}": float(rb), f"f1_best_{thr:g}": float(fb)})
    return row


def auc(row, thresholds, kind=""):
    f1 = [row[f"f1{kind}_{thr:g}"] for thr in thresholds]
    return float(np.trapezoid(f1, thresholds) / (thresholds[-1] - thresholds[0]))
