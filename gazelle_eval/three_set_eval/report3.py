#!/usr/bin/env python3
"""Tables of the three-set eval (score3.sbatch): one row per model, path and set, per split.

  python report3.py [--splits val_kid val_exp val_chunk]   -> scores/report3.csv, scores/report3.md

Columns: spatial AUC-Judd / F1 / AAE (fixation frames), dynamics ADE / DTW (mean over samples) / step-length
mean ratio / JSD, tIoU F1@0.25 and AUC with the tuned detector setting (com and peak paths only).
tIoU reuse: set A of the 8x8 models = set B (their paths already are frames 0, 8, 16, ... + interpolation);
set C of v64 = set B (it predicts every frame either way). Missing results are left empty.
"""
import argparse
import json
import os
from pathlib import Path

R = Path(os.environ.get("R3", Path(__file__).resolve().parent)) / "scores"
MODELS = ["vjepaL", "unfrozen", "speech", "v64", "klfix", "ftenc", "ws64", "face", "ws8"]
PATHS = ["com", "peak", "sample"]
SETS = {"A": "frames 0, 8, 16, ... only", "B": "every frame, 8x8 interpolated", "C": "every frame, all predicted"}


def fix_dir(split, model, set_, path):
    src = {"A": "sampled" if model not in ("v64", "ws64") else "sampled_every8", "B": "sampled",
           "C": "tiled" if model not in ("v64", "ws64") else "sampled"}[set_]
    return R / split / f"fix_{model}_{src}_{path}" / "result.json"


def load(p):
    return json.load(open(p)) if p.exists() and p.stat().st_size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val_kid", "val_exp", "val_chunk"])
    a = ap.parse_args()
    rows = []
    for split in a.splits:
        for s in SETS:
            sp, dy = load(R / split / s / "spatial.json"), load(R / split / s / "dynamics.json")
            names = [(m, k) for m in MODELS for k in PATHS] + [("center", "-")]
            for m, k in names:
                n = m if m == "center" else f"{m}_{k}"
                row = {"split": split, "set": s, "model": m, "path": k}
                x = (sp or {}).get("methods", {}).get(n)
                if x and x.get("num_frames"):
                    row.update(spatial_AUC=x["AUC"], spatial_F1=x["F1"], AAE=x["AAE"], spatial_frames=x["num_frames"])
                d = (dy or {}).get(n)
                if d:
                    row.update(ADE=d["ADE_mean"], DTW=d["DTW_mean"], steps_ratio=d["disp_mean_ratio"], JSD=d["jsd"])
                if m != "center" and k != "sample":
                    f = load(fix_dir(split, m, s, k))
                    t = (f or {}).get("tuned") or (f or {}).get("default")  # default only with --no-sweep
                    if t:
                        row.update(tIoU_F1=t["f1_at_tune_threshold"], tIoU_AUC=t["auc"])
                if len(row) > 4:
                    rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows)
    R.mkdir(parents=True, exist_ok=True)
    df.to_csv(R / "report3.csv", index=False)
    md = [f"# Three-set eval ({', '.join(f'{k}: {v}' for k, v in SETS.items())})\n"]
    for split, g in df.groupby("split", sort=False) if len(df) else []:
        md.append(f"\n## {split}\n")
        try:
            md.append(g.drop(columns="split").to_markdown(index=False, floatfmt=".3f"))
        except ImportError:
            md.append(g.drop(columns="split").round(3).to_string(index=False))
    (R / "report3.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
