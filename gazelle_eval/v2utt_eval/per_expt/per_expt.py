"""Per-experiment set-B scores (com path) of v2utt vs v2utt_speech on dataset_v2 val_chunk, val_kid and val_exp.
Spatial (AUC, F1, AAE on fixation frames) and ADE/DTW recomputed per experiment with gaze_eval; tIoU F1@0.25 and
AUC from each model's stored tuned per-clip fixation labels (scores/<split>/fix_<model>_com/labels_tuned.npz),
pooled per experiment. Writes per_expt.csv next to this file."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/work2/11913/maxwh/stampede3/gaze_eval")
from gaze_eval import data, dynamics, preds, spatial, tiou  # noqa: E402
from gaze_eval.cli import CACHE  # noqa: E402

R = Path("/work2/11913/maxwh/stampede3/runs/v2utt_eval")
M = ["v2utt", "v2utt_speech"]
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 24
SPLITS = sys.argv[2:] or ["val_chunk", "val_kid", "val_exp"]
for split in SPLITS:
    rows = []
    clips = data.load_clips("v2_" + split, data.DATA_JSONS, data.GAZELLE, CACHE / "frame_sizes.json")
    methods, _ = preds.parse_specs([f"{m}={R}/paths/{m}/{split}/com" for m in M], clips, None, 0)
    labels = {m: np.load(R / f"scores/{split}/fix_{m}_com/labels_tuned.npz") for m in M}
    by = {}
    for c in clips:
        by.setdefault(c["id"].split("_")[0], []).append(c)
    for e in sorted(by, key=int):
        cs = by[e]
        ids = {c["id"] for c in cs}
        s = spatial.evaluate({m: methods[m] for m in M}, cs, WORKERS, "all", 1)
        gts = {c["id"]: c["gaze_ref"] for c in cs if c["w"] is not None}
        try:
            d = dynamics.evaluate({m: {k: v for k, v in methods[m].items() if k in ids} for m in M}, gts)
        except SystemExit:
            d = {m: {} for m in M}
        for m in M:
            ng, npred, tp = 0, 0, np.zeros(len(tiou.THRESHOLDS))
            for c in cs:
                if c["id"] not in labels[m].files:
                    continue
                g = data.label_events(data.fill_unknown(c["fix"]))
                p = data.label_events(labels[m][c["id"]])
                ng += len(g)
                npred += len(p)
                tp += tiou.match_counts(g, p, tiou.THRESHOLDS)
            _, _, f1 = tiou.prf(tp, npred, ng)
            th = tiou.THRESHOLDS
            x = s[m]
            rows.append(dict(split=split, expt=e, model=m, clips=len(cs), frames=x.get("num_frames", 0),
                             AUC=x.get("AUC"), F1=x.get("F1"), AAE=x.get("AAE"), ADE=d[m].get("ADE_mean"),
                             DTW=d[m].get("DTW_mean"), tIoU_F1=float(f1[th.index(0.25)]),
                             tIoU_AUC=float(np.trapezoid(f1, th) / (th[-1] - th[0])), n_gt_fix=ng))
        print(split, e, len(cs), "done", flush=True)
    out = Path(__file__).resolve().parent / f"per_expt_{split}.csv"  # one file per split, written when it ends
    w = csv.DictWriter(open(out, "w"), fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    print("wrote", out, flush=True)
