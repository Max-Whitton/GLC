"""Alignment-with-human-dynamics metrics (GazeFlow paper Sec. 4.1, Appendix E.3), from
GazeFlow/src/gazeflow/dynamics.py and scripts/evaluate_dynamics.py, unchanged in definition.

All in reference pixels (frame diagonal 800). A ground-truth path is (T, 2) with NaN for frames without valid
gaze; predictions are (K, T, 2).
  ADE           per sample, mean Euclidean error over valid frames; per clip "mean" over samples and "best"
                (min) over samples; averaged over clips
  DTW           per sample, minimum summed Euclidean cost over monotone warpings / ground-truth length, invalid
                frames dropped from both sequences; mean and best as ADE
  step length   frame-to-frame displacement, on steps whose two frames both have valid ground truth (for
                predictions and humans alike); reported as mean and median ratio to the human steps
  JSD           Jensen-Shannon divergence (natural log) between the step-length histograms of a method and of
                humans, 100 bins spanning the union range of humans and ALL methods scored together. So JSD values
                are comparable only between methods scored in the same call: score every method in one call.
Only clips that have predictions from every method and some valid ground truth are scored.
"""

import numpy as np

JSD_BINS = 100


def _valid(gt):
    return np.isfinite(gt).all(axis=-1)


def ade(samples, gt):
    v = _valid(gt)
    if not v.any():
        return np.full(samples.shape[0], np.nan)
    return np.linalg.norm(samples[:, v] - gt[v], axis=-1).mean(axis=1)


def dtw(samples, gt):
    v = _valid(gt)
    pred, ref = samples[:, v].astype(np.float64), gt[v].astype(np.float64)
    K, n, m = pred.shape[0], pred.shape[1], ref.shape[0]
    if m == 0:
        return np.full(K, np.nan)
    prev2 = np.full((K, n + 1), np.inf)
    prev2[:, 0] = 0.0
    prev1 = np.full((K, n + 1), np.inf)
    for s in range(2, n + m + 1):
        i = np.arange(max(1, s - m), min(n, s - 1) + 1)
        cost = np.linalg.norm(pred[:, i - 1] - ref[s - i - 1], axis=-1)
        cur = np.full((K, n + 1), np.inf)
        cur[:, i] = cost + np.minimum(np.minimum(prev1[:, i - 1], prev1[:, i]), prev2[:, i - 1])
        prev2, prev1 = prev1, cur
    return prev1[:, n] / m


def step_displacements(traj, gt):
    v = _valid(gt)
    keep = v[1:] & v[:-1]
    return np.linalg.norm(np.diff(traj, axis=0), axis=-1)[keep]


def jsd(p, q):
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2.0

    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log(a[nz] / b[nz])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def evaluate(methods, gts):
    """methods {name: {clip id: (K, T, 2)}}, gts {clip id: (T, 2)} -> {"human": ..., name: metrics}."""
    clip_ade = {n: ([], []) for n in methods}
    clip_dtw = {n: ([], []) for n in methods}
    disp = {n: [] for n in methods}
    human = []
    for cid, gt in gts.items():
        if not all(cid in p for p in methods.values()) or not _valid(gt).any():
            continue
        human.append(step_displacements(gt, gt))
        for n, p in methods.items():
            s = p[cid][:, :len(gt)].astype(np.float64)
            a, d = ade(s, gt), dtw(s, gt)
            clip_ade[n][0].append(a.mean()), clip_ade[n][1].append(a.min())
            clip_dtw[n][0].append(d.mean()), clip_dtw[n][1].append(d.min())
            disp[n].extend(step_displacements(x, gt) for x in s)
    if not human:
        raise SystemExit("no clip has predictions from every method and valid ground-truth gaze")
    human = np.concatenate(human)
    disp = {n: np.concatenate(v) for n, v in disp.items()}
    edges = np.linspace(min(human.min(), *(d.min() for d in disp.values())),
                        max(human.max(), *(d.max() for d in disp.values())), JSD_BINS + 1)
    hh = np.histogram(human, bins=edges)[0].astype(np.float64)
    out = {"human": {"disp_mean_px": float(human.mean()), "disp_median_px": float(np.median(human))},
           "jsd_bins": {"n": JSD_BINS, "min_px": float(edges[0]), "max_px": float(edges[-1]), "methods": list(methods)}}
    for n in methods:
        d = disp[n]
        out[n] = {"num_clips": len(clip_ade[n][0]),
                  "ADE_mean": float(np.mean(clip_ade[n][0])), "ADE_best": float(np.mean(clip_ade[n][1])),
                  "DTW_mean": float(np.mean(clip_dtw[n][0])), "DTW_best": float(np.mean(clip_dtw[n][1])),
                  "disp_mean_px": float(d.mean()), "disp_median_px": float(np.median(d)),
                  "disp_mean_ratio": float(d.mean() / human.mean()),
                  "disp_median_ratio": float(np.median(d) / np.median(human)),
                  "jsd": jsd(np.histogram(d, bins=edges)[0].astype(np.float64), hh)}
    return out
