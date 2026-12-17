"""Quick checks that need no data: python -m pytest tests (or python tests/test_basic.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaze_eval import data, direct, dynamics, preds, tiou  # noqa: E402


def test_fill_unknown():
    a = np.array([1, -1, 1, 0, -1, 1, -1, -1, 0, -1])
    assert data.fill_unknown(a).tolist() == [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    assert data.fill_unknown(np.array([-1, 1, 1])).tolist() == [1, 1, 1]  # leading unknown takes its only neighbor


def test_label_events():
    ev = data.label_events(np.array([0, 1, 1, 0, 1, 0, 0, 1]))
    assert np.allclose(ev * data.FPS, [[1, 3], [4, 5], [7, 8]])
    assert data.label_events(np.zeros(5)).shape == (0, 2)


def test_matching():
    gt = np.array([[0.0, 1.0], [2.0, 3.0]])
    assert tiou.match_counts(gt, gt, [0.25, 0.95]).tolist() == [2, 2]
    pred = np.array([[0.0, 0.5], [2.5, 3.0], [5, 6]])  # IoU 0.5, 0.5, 0
    assert tiou.match_counts(gt, pred, [0.25, 0.5]).tolist() == [2, 0]
    # one pred overlapping two gts can match only one
    assert tiou.match_counts(np.array([[0, 1.0], [1, 2.0]]), np.array([[0, 2.0]]), [0.25]).tolist() == [1]
    n_gt, tp, n_pred = np.array([2]), np.array([[[2, 0]]]), np.array([[3]])
    row = tiou.summarize(n_gt, tp, n_pred, [0.25, 0.5])
    assert abs(row["f1_0.25"] - 0.8) < 1e-9 and row["f1_0.5"] == 0


def test_dynamics_identity():
    gt = np.cumsum(np.random.default_rng(0).normal(size=(50, 2)), 0)
    r = dynamics.evaluate({"same": {"c": gt[None]}}, {"c": gt})
    assert r["same"]["ADE_mean"] == 0 and r["same"]["DTW_mean"] == 0 and r["same"]["jsd"] == 0
    assert abs(r["same"]["disp_mean_ratio"] - 1) < 1e-12


def test_keep_every():
    x = np.arange(20, dtype=float)
    path = np.stack([x, 2 * x], -1)[None] ** 2  # nonlinear, so interpolation shows
    out = preds.keep_every(path, 8)
    assert np.allclose(out[0, [0, 8, 16], 0], [0, 64, 256])  # kept frames unchanged
    assert np.isclose(out[0, 4, 0], 32) and np.isclose(out[0, 19, 0], 256)  # midpoint; held after the last kept
    sparse = np.full_like(path, np.nan)
    sparse[:, ::8] = path[:, ::8]
    assert np.allclose(preds.keep_every(sparse, 8), out)  # NaN between sampled frames gives the same
    assert preds.parse_spec("a=/x/y,every=8,offset=4") == ("a", "/x/y", 8, 4)
    assert preds.parse_spec("a=/x/y", every=8) == ("a", "/x/y", 8, 0)


def test_direct():
    p = np.array([0.9, 0.9, 0.1, 0.9, 0.1, 0.1, 0.1, 0.9])
    assert direct.to_labels(p, 0.5, 0, 1).tolist() == [1, 1, 0, 1, 0, 0, 0, 1]
    assert direct.to_labels(p, 0.5, 1, 1).tolist() == [1, 1, 1, 1, 0, 0, 0, 1]  # 1-frame gap merged
    assert direct.to_labels(p, 0.5, 1, 2).tolist() == [1, 1, 1, 1, 0, 0, 0, 0]  # merged first, then short ones dropped
    assert direct.to_labels(np.zeros(4), 0.5, 2, 2).tolist() == [0, 0, 0, 0]
    assert np.allclose(direct.keep_every(np.array([0, 9, 4, 9, 9.0]), 2), [0, 2, 4, 6.5, 9])
    fix = np.array([1, 1, 0, 0, 1, 1])
    ps, gts, info = direct.build_stretches([{"id": "c", "fix": fix}], {"c": np.array([1, 1, np.nan, 0, 1, 1.0])})
    assert [len(x) for x in ps] == [2, 3] and info["frames"] == 5  # cut at the missing frame
    r = direct.score([direct.to_labels(x, 0.5, 0, 1) for x in ps], gts)
    assert np.isclose(r["auc"], 1) and r["n_gt"] == r["n_pred"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
