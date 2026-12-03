"""Fixation detection on predicted gaze, detector-setting sweep, and tIoU F1 / AUC scoring against the
data_jsons fixation labels.

Per clip: the Neon detector (detect.py) runs on the predicted path (each of its K samples); its fixations and
the ground-truth fixations (data_jsons labels, data.fill_unknown + data.label_events) are matched by temporal IoU
(tiou.py), pooled over the clips of the split.

Tuning (sweep):
  1. coarse grid over thr0_mult x gain x min_len x ang_thr x time_thr (COARSE below, 4800 settings) plus the
     Neon default, scored with the first `tune_samples` samples of each clip
  2. fine grid around the best coarse setting (each parameter scaled or shifted a little, FINE below)
  3. the setting with the highest F1 at `tune_threshold` (IoU 0.25) wins ("tuned"); the Neon default is
     reported next to it ("default")
By default the search runs on the evaluation split itself, which flatters "tuned" a little (the setting is
picked on the data it is reported on); pass a separate tuning split (tune_runs) to avoid that.
"""

import itertools
import json
import logging
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, detect, tiou
from .flow import load_flow

log = logging.getLogger("gaze_eval.fixations")

COARSE = dict(thr0_mult=[0.25, 0.4, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4], gain=[0, 0.3, 0.6, 1.0, 1.5],
              min_len=[0.04, 0.07, 0.1, 0.15, 0.2, 0.3], ang_thr=[1, 2, 4, 8], time_thr=[0.01, 0.02, 0.06, 0.1])


def fine_grid(b):
    return dict(thr0_mult=[b["thr0_mult"] * f for f in (0.8, 0.9, 1, 1.1, 1.25)],
                gain=sorted({max(0.0, round(b["gain"] + d, 3)) for d in (-0.2, -0.1, 0, 0.1, 0.2)}),
                min_len=sorted({max(0.02, round(b["min_len"] + d, 3)) for d in (-0.02, 0, 0.02, 0.04)}),
                ang_thr=[b["ang_thr"] * f for f in (0.75, 1, 1.25)],
                time_thr=[b["time_thr"] * f for f in (0.5, 1, 1.5)])


def grid(axes):
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


def key(c):
    return tuple(round(float(c[k]), 4) for k in detect.PARAMS)


RUNS = {}  # "eval" / "tune" -> list of runs; filled before the pool forks, so workers share them
THRESHOLDS = list(tiou.THRESHOLDS)


def build_runs(clips, paths, cache, split):
    """Runs (one per clip with frames, optic flow, ground truth and a prediction) and skip counts."""
    runs, skipped = [], {}
    for c in clips:
        why = None
        if c["w"] is None:
            why = "no tar"
        elif c["id"] not in paths:
            why = "no prediction"
        else:
            flow = load_flow(cache, split, c["id"])
            if flow is None:
                why = "no optic flow (no images, or run `flow` first)"
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        p = np.asarray(paths[c["id"]], dtype=np.float64)[:, :len(c["fix"])]
        if p.shape[1] < len(c["fix"]):  # shorter prediction: pad with NaN (the detector interpolates/holds)
            p = np.concatenate([p, np.full((p.shape[0], len(c["fix"]) - p.shape[1], 2), np.nan)], 1)
        runs.append(dict(id=c["id"], w=c["w"], h=c["h"], flow=flow, gt=data.label_events(data.fill_unknown(c["fix"])),
                         paths=p / data.ref_scale(c["w"], c["h"])))  # reference px -> frame px
    return runs, skipped


def run_counts(which, setting, ks, keep_labels=False):
    runs = RUNS[which]
    n_gt = np.array([len(r["gt"]) for r in runs])
    tp = np.zeros((len(runs), len(ks), len(THRESHOLDS)), int)
    n_pred = np.zeros((len(runs), len(ks)), int)
    labels, failed = {}, 0
    for i, r in enumerate(runs):
        for j, k in enumerate(ks):
            try:
                lab = detect.detect_labels(r["paths"][k], r["w"], r["h"], r["flow"], setting, run_id=f"{r['id']}_{k}")
            except (ValueError, AssertionError):  # e.g. too little valid gaze: counts as no fixations detected
                lab = np.zeros(len(r["paths"][k]), np.int8)
                failed += 1
            ev = data.label_events(lab)
            n_pred[i, j] = len(ev)
            tp[i, j] = tiou.match_counts(r["gt"], ev, THRESHOLDS)
            if keep_labels and k == 0:
                labels[r["id"]] = lab
    return n_gt, tp, n_pred, labels, failed


def _evaluate(task):
    which, setting, ks = task
    try:
        n_gt, tp, n_pred, _, failed = run_counts(which, setting, ks)
        return {**setting, **tiou.summarize(n_gt, tp, n_pred, THRESHOLDS), "detector_failed": failed}
    except Exception as e:  # one failing setting must not stop the search
        return {**setting, "error": repr(e)}


def _counts(task):
    return run_counts(*task)


def sweep_and_score(eval_runs, out, tune_runs=None, tune_threshold=0.25, tune_samples=10, workers=8,
                    do_sweep=True, meta=None):
    """Tune (unless do_sweep is False), score the tuned and default settings on eval_runs with every sample,
    and write grid.csv, curve.csv, result.json and labels_<setting>.npz (sample 0's per-frame labels) to out."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    THRESHOLDS[:] = sorted(set(tiou.THRESHOLDS) | {tune_threshold})
    tune = f"f1_{tune_threshold:g}"
    RUNS["eval"] = eval_runs
    RUNS["tune"] = tune_runs if tune_runs is not None else eval_runs
    n_samples = min(r["paths"].shape[0] for r in eval_runs)
    n_tune = min(r["paths"].shape[0] for r in RUNS["tune"])
    tune_ks = list(range(min(tune_samples, n_tune)))
    t0 = time.time()
    df = pd.DataFrame()
    with Pool(workers) as pool:
        chosen = {"default": dict(detect.DEFAULT)}
        if do_sweep:
            coarse = grid(COARSE) + [dict(detect.DEFAULT)]
            rows = pool.map(_evaluate, [("tune", c, tune_ks) for c in coarse], chunksize=1)
            log.info(f"coarse: {len(coarse)} settings, {time.time() - t0:.0f}s")
            ok = pd.DataFrame(rows)
            if tune not in ok:
                raise SystemExit(f"every coarse setting failed, e.g. {rows[0].get('error')}")
            ok = ok.dropna(subset=[tune])
            b = ok.loc[ok[tune].idxmax()].to_dict()
            seen = {key(c) for c in coarse}
            fine = [c for c in grid(fine_grid(b)) if key(c) not in seen]
            rows += pool.map(_evaluate, [("tune", c, tune_ks) for c in fine], chunksize=1)
            log.info(f"fine: {len(fine)} settings, {time.time() - t0:.0f}s")
            df = pd.DataFrame(rows)
            if "error" in df:
                n_err = int(df.error.notna().sum())
                if n_err:
                    log.warning(f"{n_err} settings failed, e.g. {df.error.dropna().iloc[0]}")
            df = df[df[tune].notna()]
            best = df.loc[df[tune].idxmax()]
            chosen = {"tuned": {k: float(best[k]) for k in detect.PARAMS}, **chosen}
        final, labels = {}, {}
        for name, s in chosen.items():
            parts = pool.map(_counts, [("eval", s, [k], k == 0) for k in range(n_samples)], chunksize=1)
            final[name] = tiou.summarize(parts[0][0], np.concatenate([q[1] for q in parts], 1),
                                         np.concatenate([q[2] for q in parts], 1), THRESHOLDS)
            labels[name] = parts[0][3]
            final[name]["detector_failed"] = int(sum(q[4] for q in parts))
    log.info(f"final scoring with {n_samples} sample(s), total {time.time() - t0:.0f}s")

    curve_thr = sorted(set(tiou.THRESHOLDS))
    if len(df):
        df["auc"] = df.apply(lambda r: tiou.auc(r, curve_thr), axis=1)
        df["auc_best"] = df.apply(lambda r: tiou.auc(r, curve_thr, "_best"), axis=1)
        df.sort_values(tune, ascending=False).to_csv(out / "grid.csv", index=False)
    pd.DataFrame([{"setting": n, "iou_threshold": t, **{f"{m}{k}": r[f"{m}{k}_{t:g}"] for m in ("precision", "recall", "f1")
                                                        for k in ("", "_best")}, "f1_sd": r[f"f1_sd_{t:g}"]}
                  for n, r in final.items() for t in curve_thr]).to_csv(out / "curve.csv", index=False)
    for n, lab in labels.items():
        np.savez_compressed(out / f"labels_{n}.npz", **lab)
    result = {**(meta or {}), "runs": len(eval_runs), "tune_runs": len(RUNS["tune"]),
              "tuned_on_eval_split": tune_runs is None, "samples": n_samples, "tune_samples": len(tune_ks),
              "tune_threshold": tune_threshold, "curve_thresholds": curve_thr,
              "matching": "one-to-one, max matches with IoU > threshold",
              "events": "per-frame labels -> runs of fixation frames, [first, last + 1) / 30 s, for both sides",
              "auc": "trapezoid area under F1 vs IoU threshold / threshold range",
              "mean": "F1 of each sample pooled over clips, averaged over samples",
              "best": "per clip the sample with the highest F1, pooled over clips (upper bound)",
              "thr0_px_s": f"{detect.REF_THR0} * sqrt(W*H/({detect.REF_W}*{detect.REF_H})) * thr0_mult",
              "window_size": detect.WINDOW}
    for n, r in final.items():
        result[n] = {"setting": chosen[n], "f1_at_tune_threshold": r[tune],
                     "precision_at_tune_threshold": r[f"precision_{tune_threshold:g}"],
                     "recall_at_tune_threshold": r[f"recall_{tune_threshold:g}"],
                     "f1_best_at_tune_threshold": r[f"f1_best_{tune_threshold:g}"],
                     "auc": tiou.auc(r, curve_thr), "auc_best": tiou.auc(r, curve_thr, "_best"),
                     "n_gt": r["n_gt"], "n_pred_mean": r["n_pred_mean"],
                     "detector_failed": r["detector_failed"]}  # clip-samples the detector could not process
    json.dump(result, open(out / "result.json", "w"), indent=1)
    return result
