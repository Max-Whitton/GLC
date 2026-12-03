#!/usr/bin/env python3
"""Table of the dataset_v2 eval (score.sbatch): v2utt vs v2utt_speech, sets A (frames 0, 8, 16, ...) and B (every
frame), per split -> scores/report_v2.{csv,md}. Columns as runs/glc_paths_3sets/report3.py; tIoU of A = B for these
models; the human row has tIoU only (detector on human gaze vs the fixation labels).
Out-of-the-box baselines (score_ootb.sbatch, 2026-12-02): glc_zeroshot (GLC Ego4D, MViT 8x8, aligned windows) and
gazeflow (K=50 samples). When dynamics_all.json exists (all 10 path methods in one call) its numbers replace
dynamics.json, so JSD is comparable across every row of a split/set."""
import json
from pathlib import Path
import pandas as pd
import sys
R = Path(__file__).resolve().parent / (sys.argv[1] if len(sys.argv) > 1 else "scores")  # or scores_noun
MODELS, PATHS = ["v2utt", "v2utt_speech", "glc_zeroshot"], ["com", "peak", "sample"]
load = lambda p: json.load(open(p)) if p.exists() and p.stat().st_size else None
rows = []
for split in ["val_kid", "val_exp", "val_chunk"]:
    for s in ["A", "B"]:
        sp = load(R / split / s / "spatial.json") or {"methods": {}}
        sp["methods"].update((load(R / split / s / "spatial_ootb.json") or {}).get("methods", {}))
        dy = load(R / split / s / "dynamics_all.json") or load(R / split / s / "dynamics.json")
        for m, k in [(m, k) for m in MODELS for k in PATHS] + [("gazeflow", "-"), ("center", "-"), ("human", "-")]:
            n = m if k == "-" else f"{m}_{k}"
            row = {"split": split, "set": s, "model": m, "path": k}
            x = (sp or {}).get("methods", {}).get(n)
            if x and x.get("num_frames"):
                row.update(spatial_AUC=x["AUC"], spatial_F1=x["F1"], AAE=x["AAE"], spatial_frames=x["num_frames"])
            d = (dy or {}).get(n)
            if d and m != "human":
                row.update(ADE=d["ADE_mean"], DTW=d["DTW_mean"], steps_ratio=d["disp_mean_ratio"], JSD=d["jsd"])
            if k in ("com", "peak") or m in ("human", "gazeflow"):
                t = ((load(R / split / f"fix_{n}" / "result.json") or {}).get("tuned")
                     or (load(R / split / f"fix_{n}" / "result.json") or {}).get("default"))
                if t:
                    row.update(tIoU_F1=t["f1_at_tune_threshold"], tIoU_AUC=t["auc"])
            if len(row) > 4:
                rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(R / "report_v2.csv", index=False)
md = [f"# {R.name}: dataset_v2 eval (A: frames 0, 8, 16, ... only; B: every frame, 8x8 interpolated). Utterance clips (median 36 frames): tIoU not comparable to v1."]
for split, g in df.groupby("split", sort=False):
    md += [f"\n## {split}\n", g.drop(columns="split").round(3).to_string(index=False)]
(R / "report_v2.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
