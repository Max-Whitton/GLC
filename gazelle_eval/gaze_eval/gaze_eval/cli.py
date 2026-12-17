"""gaze_eval command line. Run `python -m gaze_eval <command> -h` for each command's options.

  flow       compute and cache the optic flow of every clip of a split (needed once per split, CPU)
  gt         summarize the ground-truth fixations of a split (counts, durations, by fixation_source)
  fixations  detect fixations on one method's paths, sweep the detector settings, score tIoU F1 and AUC
  direct     tIoU F1 and AUC of fixations a model predicts directly (per-frame probability), sweeping threshold,
             merge distance and minimum length on one split
  dynamics   ADE / DTW / step length / JSD of one or more methods (score all methods in one call: JSD bins
             span every method given)
  spatial    GazeFlow's spatial metrics (AUC-Judd, adaptive F1 / P / R, AAE) on fixation=1 frames (8 per clip)
  report     collect dynamics.json and fixation result.json files into one table (CSV + Markdown)
"""

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import data

PKG = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("GAZE_EVAL_CACHE", PKG / "cache"))
log = logging.getLogger("gaze_eval")


def _clips(args):
    clips = data.load_clips(args.split, args.data_root, args.gazelle_root, CACHE / "frame_sizes.json")
    if getattr(args, "ref_type", None):  # dataset_v2 only: noun / pronoun utterances (2026-12-02)
        clips = [c for c in clips if c.get("ref_type") == args.ref_type]
    return clips[:args.max_clips] if args.max_clips else clips


def _workers(n):
    return n or max(1, int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 2)) - 2)


def cmd_flow(args):
    import cv2

    from . import flow

    cv2.setNumThreads(1)
    clips = _clips(args)
    by_tar = {}
    for c in clips:
        by_tar.setdefault(c["tar"], []).append(c)
    tasks = [(args.gazelle_root, CACHE, args.split, t, cs[i:i + 10]) for t, cs in by_tar.items() for i in range(0, len(cs), 10)]
    log.info(f"{args.split}: {len(clips)} clips in {len(by_tar)} tars, {len(tasks)} tasks")
    rows = []
    with ProcessPoolExecutor(_workers(args.workers)) as pool:
        for n, f in enumerate(as_completed([pool.submit(flow.compute_tar, t) for t in tasks]), 1):
            rows += f.result()
            if n % 25 == 0:
                log.info(f"{n}/{len(tasks)} tasks")
    status = {}
    for _, s in rows:
        status[s] = status.get(s, 0) + 1
    log.info(f"optic flow in {CACHE / 'optic_flow' / args.split}: {status}")


def cmd_gt(args):
    clips = _clips(args)
    by_src, durs = {}, []
    for c in clips:
        lab = data.fill_unknown(c["fix"])
        ev = data.label_events(lab)
        s = by_src.setdefault(str(c["source"]), {"clips": 0, "frames": 0, "fixation_frames": 0, "fixations": 0})
        s["clips"] += 1
        s["frames"] += int((c["fix"] >= 0).sum())
        s["fixation_frames"] += int((c["fix"] == 1).sum())
        s["fixations"] += len(ev)
        durs += list((ev[:, 1] - ev[:, 0]) * data.FPS)
    for s in by_src.values():
        s["fixation_share"] = s["fixation_frames"] / max(s["frames"], 1)
    d = np.array(durs)
    out = {"split": args.split, "clips": len(clips), "clips_without_tar": sum(c["w"] is None for c in clips),
           "fixations": len(d), "duration_frames_percentiles_5_25_50_75_95": np.round(np.percentile(d, [5, 25, 50, 75, 95]), 1).tolist(),
           "single_frame_fixations": int((d == 1).sum()),
           "unknown_frames": int(sum((c["fix"] < 0).sum() for c in clips)),
           "fixation_frames_with_missing_gaze": int(sum(((c["fix"] == 1) & ~np.isfinite(c["gaze_ref"]).all(1)).sum() for c in clips)),
           "by_fixation_source": by_src}
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)


def cmd_fixations(args):
    import cv2

    from . import fixations, preds

    cv2.setNumThreads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    clips = _clips(args)
    methods, info = preds.parse_specs([args.pred], clips, args.every, args.offset)
    name, paths = next(iter(methods.items()))
    runs, skipped = fixations.build_runs(clips, paths, CACHE, args.split)
    log.info(f"{name} on {args.split}: {len(runs)} clips, {sum(len(r['gt']) for r in runs)} ground-truth fixations, "
             f"{runs[0]['paths'].shape[0] if runs else 0} sample(s); skipped {skipped}")
    tune_runs, tune_info = None, None
    if args.tune_split:
        tclips = data.load_clips(args.tune_split, args.data_root, args.gazelle_root, CACHE / "frame_sizes.json")
        tpaths = next(iter(preds.parse_specs([args.tune_pred or args.pred], tclips, args.every, args.offset)[0].values()))
        tune_runs, tskip = fixations.build_runs(tclips, tpaths, CACHE, args.tune_split)
        tune_info = {"tune_split": args.tune_split, "tune_pred": args.tune_pred, "tune_skipped": tskip}
        log.info(f"tuning on {args.tune_split}: {len(tune_runs)} clips; skipped {tskip}")
    meta = {"method": name, "pred": args.pred, "frames": info[name], "split": args.split, "data_root": str(args.data_root),
            "ground_truth": "data_jsons per-frame `fixation` labels", "skipped": skipped, **(tune_info or {})}
    r = fixations.sweep_and_score(runs, args.out, tune_runs, args.tune_threshold, args.tune_samples,
                                  _workers(args.workers), do_sweep=not args.no_sweep, meta=meta)
    for n in ("tuned", "default"):
        if n in r:
            x = r[n]
            print(f"{name} {n}: F1@{args.tune_threshold:g} {x['f1_at_tune_threshold']:.3f} "
                  f"(P {x['precision_at_tune_threshold']:.3f} R {x['recall_at_tune_threshold']:.3f})  AUC {x['auc']:.3f}  "
                  f"best-of-K F1 {x['f1_best_at_tune_threshold']:.3f} AUC {x['auc_best']:.3f}  setting {x['setting']}")


def cmd_direct(args):
    from . import direct, preds

    name, root, every, offset = preds.parse_spec(args.pred, args.every, args.offset)

    def load(split):
        return _clips(argparse.Namespace(**{**vars(args), "split": split}))

    r = direct.evaluate(root, load, args.splits, args.tune_split, args.out, every, offset, args.cover,
                        _workers(args.workers), {"method": name, "pred": args.pred, "every": every, "offset": offset,
                                                 "cover": args.cover})
    print(f"{name}: setting {r['setting']} (best AUC on {args.tune_split})")
    for s, x in r["splits"].items():
        print(f"{s:10s} AUC {x['auc']:.3f}  F1@0.25 {x['f1_0.25']:.3f} (P {x['precision_0.25']:.3f} R {x['recall_0.25']:.3f})  "
              f"fixations {x['n_pred']} predicted / {x['n_gt']} true  clips {x['clips']}  stretches {x['stretches']}  "
              f"always-fixation AUC {x['always']['auc']:.3f}")


def cmd_dynamics(args):
    from . import dynamics, preds

    clips = _clips(args)
    gts = {c["id"]: c["gaze_ref"] for c in clips if c["w"] is not None}
    methods, info = preds.parse_specs(args.pred, clips, args.every, args.offset)
    if args.subsample > 1:  # score only frames 0, N, 2N, ...: both ground truth and predictions
        n = args.subsample
        gts = {k: v[::n] for k, v in gts.items()}
        methods = {m: {k: v[:, ::n] for k, v in p.items()} for m, p in methods.items()}
        info = {m: f"{i}; scored on frames 0, {n}, {2 * n}, ... only (steps are {n}-frame steps)" for m, i in info.items()}
    r = dynamics.evaluate(methods, gts)
    r["split"] = args.split
    r["subsample"] = args.subsample
    for n in methods:
        r[n]["frames"] = info[n]
    h = r["human"]
    print(f"human  steps mean {h['disp_mean_px']:.1f}px  median {h['disp_median_px']:.1f}px")
    for n in methods:
        m = r[n]
        print(f"{n}  clips {m['num_clips']}  ADE {m['ADE_mean']:.1f} best {m['ADE_best']:.1f}  DTW {m['DTW_mean']:.1f} "
              f"best {m['DTW_best']:.1f}  steps {m['disp_mean_ratio']:.2f}x mean {m['disp_median_ratio']:.2f}x median  "
              f"JSD {m['jsd']:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(r, open(args.out, "w"), indent=1)


def cmd_spatial(args):
    from . import preds, spatial

    clips = _clips(args)
    specs = [s for s in args.pred if s != "center"]
    methods, info = preds.parse_specs(specs, clips, args.every, args.offset) if specs else ({}, {})
    if "center" in args.pred:
        methods["center"], info["center"] = None, "center-bias baseline (frame center)"
    r = spatial.evaluate(methods, clips, _workers(args.workers), args.frames, args.subsample)
    for n, m in r.items():
        m["frames"] = info[n]
        if m["num_frames"]:
            print(f"{n}  clips {m['num_clips']}  frames {m['num_frames']}  AUC {m['AUC']:.3f}  F1 {m['F1']:.3f}  "
                  f"P {m['Precision']:.3f}  R {m['Recall']:.3f}  AAE {m['AAE']:.2f}  "
                  f"(no prediction on {m['frames_without_prediction']} frames, {m['missing_clips']} clips missing)")
        else:
            print(f"{n}  no scored frames ({m['missing_clips']} clips missing)")
    r = {"split": args.split, "protocol": spatial.__doc__.split("\n\n")[0], "sigma": spatial.SIGMA,
         "eval_frames": args.frames, "subsample": args.subsample,
         "eval_frames_per_clip": spatial.N_EVAL_FRAMES if args.frames == "gazeflow" else None,
         "aae_fov_deg": 60, "methods": r}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(r, open(args.out, "w"), indent=1)


def cmd_report(args):
    import pandas as pd

    dyn = json.load(open(args.dynamics)) if args.dynamics else {}
    fix = {}
    for spec in args.fixations or []:
        n, p = spec.split("=", 1)
        fix[n] = json.load(open(Path(p) / "result.json" if Path(p).is_dir() else p))
    names = [n for n in dyn if n not in ("human", "jsd_bins", "split", "subsample")] + [n for n in fix if n not in dyn]
    rows = []
    for n in names:
        d, f = dyn.get(n, {}), fix.get(n, {})
        row = {"method": n, "clips": d.get("num_clips"), "ADE_mean": d.get("ADE_mean"), "ADE_best": d.get("ADE_best"),
               "DTW_mean": d.get("DTW_mean"), "DTW_best": d.get("DTW_best"), "steps_mean_ratio": d.get("disp_mean_ratio"),
               "steps_median_ratio": d.get("disp_median_ratio"), "JSD": d.get("jsd")}
        for s in ("tuned", "default"):
            if s in f:
                row[f"F1@0.25_{s}"] = f[s]["f1_at_tune_threshold"]
                row[f"AUC_{s}"] = f[s]["auc"]
                if f.get("samples", 1) > 1:
                    row[f"F1@0.25_{s}_best"] = f[s]["f1_best_at_tune_threshold"]
                    row[f"AUC_{s}_best"] = f[s]["auc_best"]
        rows.append(row)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:  # no tabulate
        md = df.round(3).to_string(index=False)
    out.with_suffix(".md").write_text(md + "\n")
    print(df.round(3).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser(prog="gaze_eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=data.DATA_JSONS, help="folder with <split>.json")
    p.add_argument("--gazelle-root", type=Path, default=data.GAZELLE, help="folder with frames/<expt>/<subject>.tar")
    p.add_argument("--max-clips", type=int, help="first N clips of the split only (smoke tests)")
    p.add_argument("--ref-type", choices=["noun", "pronoun"], help="v2 splits: only utterances of this ref_type "
                   "(the optic-flow cache stays the full split's)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("flow", help="cache optic flow for a split")
    s.add_argument("--split", default="val_kid")
    s.add_argument("--workers", type=int)
    s.set_defaults(fn=cmd_flow)

    s = sub.add_parser("gt", help="summarize ground-truth fixations")
    s.add_argument("--split", default="val_kid")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_gt)

    s = sub.add_parser("fixations", help="sweep the detector and score tIoU F1 / AUC for one method")
    s.add_argument("--split", default="val_kid")
    s.add_argument("--pred", required=True, help="name=path[,every=N[,offset=M]] to part_*.npz predictions, or `human`")
    s.add_argument("--every", type=int, help="keep every Nth predicted frame and linearly interpolate the rest "
                   "(all methods; per method: name=path,every=N)")
    s.add_argument("--offset", type=int, default=0, help="first kept frame for --every")
    s.add_argument("--out", required=True)
    s.add_argument("--tune-split", help="tune the detector on this split instead of --split")
    s.add_argument("--tune-pred", help="name=path predictions for --tune-split (default: --pred)")
    s.add_argument("--tune-threshold", type=float, default=0.25)
    s.add_argument("--tune-samples", type=int, default=10)
    s.add_argument("--no-sweep", action="store_true", help="score the Neon default setting only")
    s.add_argument("--workers", type=int)
    s.set_defaults(fn=cmd_fixations)

    s = sub.add_parser("direct", help="score directly predicted fixations (per-frame probabilities), no detector")
    s.add_argument("--pred", required=True, help="name=ROOT[,every=N[,offset=M]]; ROOT/<split>/ holds fixprob/*.npz or frames.csv.gz")
    s.add_argument("--splits", nargs="+", default=["val_chunk", "val_kid", "val_exp"])
    s.add_argument("--tune-split", default="val_chunk", help="pick threshold, merge distance and minimum length here")
    s.add_argument("--cover", help="another prediction ROOT: score only the frames it predicts too")
    s.add_argument("--every", type=int, help="keep every Nth frame's probability and interpolate the rest")
    s.add_argument("--offset", type=int, default=0, help="first kept frame for --every")
    s.add_argument("--out", required=True, help="output folder (result.json, grid.csv)")
    s.add_argument("--workers", type=int)
    s.set_defaults(fn=cmd_direct)

    s = sub.add_parser("dynamics", help="ADE / DTW / steps / JSD for one or more methods")
    s.add_argument("--split", default="val_kid")
    s.add_argument("--pred", nargs="+", required=True, help="name=path[,every=N[,offset=M]] ... (and/or `human`)")
    s.add_argument("--every", type=int, help="keep every Nth predicted frame and linearly interpolate the rest "
                   "(all methods; per method: name=path,every=N)")
    s.add_argument("--offset", type=int, default=0, help="first kept frame for --every")
    s.add_argument("--subsample", type=int, default=1, help="score only frames 0, N, 2N, ... of ground truth and "
                   "predictions (steps become N-frame steps); applied after --every")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_dynamics)

    s = sub.add_parser("spatial", help="GazeFlow spatial metrics on fixation=1 frames")
    s.add_argument("--split", default="val_kid")
    s.add_argument("--pred", nargs="+", required=True, help="name=path[,every=N[,offset=M]] ... and/or `center`")
    s.add_argument("--every", type=int, help="keep every Nth predicted frame and linearly interpolate the rest")
    s.add_argument("--offset", type=int, default=0, help="first kept frame for --every")
    s.add_argument("--frames", choices=["gazeflow", "all"], default="gazeflow",
                   help="gazeflow: GazeFlow's 8 evenly spaced frames per clip (default); all: every frame")
    s.add_argument("--subsample", type=int, default=1, help="score only frames 0, N, 2N, ... (of those --frames picks)")
    s.add_argument("--out")
    s.add_argument("--workers", type=int)
    s.set_defaults(fn=cmd_spatial)

    s = sub.add_parser("report", help="one table from dynamics.json and fixation results")
    s.add_argument("--dynamics", help="dynamics.json from one `dynamics` call")
    s.add_argument("--fixations", nargs="*", help="name=result dir (or result.json); names should match dynamics")
    s.add_argument("--out", required=True, help="output path without extension (.csv and .md are written)")
    s.set_defaults(fn=cmd_report)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.fn(args)


if __name__ == "__main__":
    main()
