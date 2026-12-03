#!/usr/bin/env python3
"""Gazelle dataset_v2: one clip per parent utterance that refers to an object (user request 2026-11-18).

Clips
  - Utterances: speech_clips/codes_dropped/utterances.csv.gz (system clock t_start/t_end), sessions with Gazelle
    frames only. Kept if the utterance refers to an object (user choice "nouns + object pronouns"):
      noun     rosetta_speech/text/utterances_ref.csv.gz is_ref: a concrete NOUN/PROPN (Brysbaert >= 4) or a
               made-up toy name (tag_referential.py)
      pronoun  otherwise, an object pronoun / demonstrative in text_en (translated for Spanish/Dutch):
               it, this, that, these, those, them (contractions such as it's / that's count). Word-list rule,
               no coreference resolution, so some non-object uses ("that's right") are included.
  - A clip is every annotated frame of the subject whose timestamp t satisfies t_start <= t < t_end (the
    annotation frames carry the same system clock). Clip length = the utterance's length in frames.
  - Kept only if annotated frames cover >= 90% of the utterance: n_frames >= 0.9 * (t_end - t_start) * cam_rate
    (user choice). No minimum length (user choice); clips can be as short as 3 frames.
  - Frames are copied from data_jsons/<split>.json unchanged (timestamp, frame_num, frame_path, raw gaze_x/gaze_y
    (not rescaled; null = missing), child/parent ROI and bboxes, fixation, fixation_source).
  - ref_words: object words as tag_referential.py writes them (made-up names as "toy <n>"); novel_words: the
    made-up names in the original text (rosetta_speech/text/toy_names.tsv, + "bossa").
  - Each clip also lists every utterance (any kind) overlapping its time span, in time order ("utterances").

Split (seed 0; units are clips; targets ~5% of clips each, as the v1 splits did with frames):
  val_exp    groups of experiments linked by shared kids (connected components), chosen so the clips sum to
             ~5% (4-6%), from at least two groups, none above 75% of val_exp; its kids appear in no other split
  val_kid    kids (with all their clips) from the remaining experiments, ~5%, keeping every remaining
             experiment in train
  val_chunk  within the remaining kids, ~5% of each experiment's clips (stratified by experiment), drawn as
             whole units: clips linked by shared frames or by a shared source annotation chunk go together, so
             no frame is in both train and val_chunk. Kids with a single unit stay in train.

Outputs (in this folder): <split>.json (one clip record per line, like gazelle/annotations), clips.csv
(one row per clip, no frames), statistics.json, README.md (written by hand).

  python build_dataset_v2.py            # fixation env (numpy, pandas)
"""
import collections
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/work2/11913/maxwh/stampede3")
OUT = Path(__file__).resolve().parent
SPLITS_V1 = ["train", "val_chunk", "val_kid", "val_exp"]
NOVEL = set(pd.read_csv(ROOT / "rosetta_speech/text/toy_names.tsv", sep="\t").name) | {"bossa"}  # made-up names
PRONOUNS = {"it", "this", "that", "these", "those", "them"}
MIN_COVERAGE = 0.9
TARGET = 0.05
SEED = 0


def pronoun_words(text):
    out = []
    for tok in re.findall(r"[a-z]+(?:'[a-z]+)?", str(text).lower()):
        w = tok.split("'")[0]
        if w in PRONOUNS:
            out.append(w)
    return out


def load_utterances():
    u = pd.read_csv(ROOT / "speech_clips/codes_dropped/utterances.csv.gz")
    u = u.merge(pd.read_csv(ROOT / "rosetta_speech/text/utterances_ref.csv.gz"), on="utt_id", how="left")
    u = u.merge(pd.read_csv(ROOT / "rosetta_speech/text/utterances_en.csv.gz")[["utt_id", "lang", "text_en"]],
                on="utt_id", how="left")
    u["pron_words"] = u.text_en.map(pronoun_words)
    u["ref_type"] = np.where(u.is_ref == True, "noun", np.where(u.pron_words.str.len() > 0, "pronoun", ""))  # noqa: E712
    return u


def load_frames():
    """(expt, subject) -> dict with sorted timestamps, frame dicts, and source (split, idx, trial, chunk, kid...)."""
    sess = collections.defaultdict(list)
    meta = {}
    for sp in SPLITS_V1:
        for rec in json.load(open(ROOT / "data_jsons" / f"{sp}.json")):
            subj = re.search(r"(__[^\\]+)$", rec["subject_dir"]).group(1)
            key = (rec["expt_id"], subj)
            meta.setdefault(key, {k: rec[k] for k in ("expt_id", "subject_id", "kid_id", "subject_dir")})
            src = (sp, rec["idx"], rec["trial_id"], rec["chunk_id"])
            for f in rec["frames"]:
                sess[key].append((f["timestamp"], f["frame_num"], src, f))
    out = {}
    for key, v in sess.items():
        v.sort(key=lambda a: (a[0], a[1]))
        out[key] = {"ts": np.array([a[0] for a in v]), "src": [a[2] for a in v], "frames": [a[3] for a in v]}
    return out, meta


def build_clips(u, frames, meta):
    by_sess = {k: g.sort_values("t_start") for k, g in u.groupby(["expt", "subject"])}
    cand = u[(u.ref_type != "") & u.in_gazelle & (u.t_end > u.t_start)]
    clips, dropped = [], collections.Counter()
    for x in cand.itertuples():
        key = (x.expt, x.subject)
        if key not in frames:
            dropped["no annotated frames in session"] += 1
            continue
        s = frames[key]
        i0, i1 = np.searchsorted(s["ts"], x.t_start, "left"), np.searchsorted(s["ts"], x.t_end, "left")
        n, expected = i1 - i0, (x.t_end - x.t_start) * x.cam_rate
        if n == 0:
            dropped["no annotated frame in the utterance"] += 1
            continue
        if n < MIN_COVERAGE * expected:
            dropped["annotated frames cover < 90%"] += 1
            continue
        fr = s["frames"][i0:i1]
        nums = [f["frame_num"] for f in fr]
        if len(set(nums)) != len(nums):
            dropped["duplicate frame numbers"] += 1
            continue
        g = by_sess[key]
        ov = g[(g.t_start < x.t_end) & (g.t_end > x.t_start)]
        m = meta[key]
        expt_dir = re.search(r"(experiment_\d+)", m["subject_dir"]).group(1)
        clips.append({
            "clip_id": x.utt_id, "expt_id": int(x.expt), "subject_id": m["subject_id"], "kid_id": m["kid_id"],
            "subject_dir": m["subject_dir"], "tar": f"frames/{expt_dir}/{x.subject}.tar",
            "utt_id": x.utt_id, "t_start": float(x.t_start), "t_end": float(x.t_end), "cam_rate": float(x.cam_rate),
            "text": x.text_clean if isinstance(x.text_clean, str) else "", "text_en": x.text_en if isinstance(x.text_en, str) else "",
            "lang": x.lang, "ref_type": x.ref_type,
            "ref_words": re.findall(r"toy \d+|\S+", x.ref_words) if isinstance(x.ref_words, str) else [],
            "novel_words": [w for w in re.findall(r"[a-z]+", str(x.text_clean).lower()) if w in NOVEL],
            "pronoun_words": list(x.pron_words), "timing_note": x.timing_note if isinstance(x.timing_note, str) else "",
            "n_frames": int(n), "coverage": round(float(n / expected), 4),
            "n_gaze": int(sum(f["gaze_x"] is not None and f["gaze_y"] is not None for f in fr)),
            "source_chunks": sorted({"%s:%d:t%d:c%d" % src for src in s["src"][i0:i1]}),
            "utterances": [{"utt_id": o.utt_id, "t_start": float(o.t_start), "t_end": float(o.t_end),
                            "text": o.text_clean if isinstance(o.text_clean, str) else "",
                            "text_en": o.text_en if isinstance(o.text_en, str) else "", "ref_type": o.ref_type}
                           for o in ov.itertuples()],
            "frames": fr,
            "_frame_keys": [(x.expt, x.subject, fn) for fn in nums],
        })
    return clips, dropped


def components(edges, nodes):
    parent = {n: n for n in nodes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = collections.defaultdict(list)
    for n in nodes:
        groups[find(n)].append(n)
    return list(groups.values())


def pick(units, sizes, target, rng, lo, hi, tries=2000, ok=lambda chosen: True):
    """Seeded greedy fill of shuffled units toward target (sum of sizes); best try within [lo, hi] closest to it."""
    best, best_err = None, None
    for _ in range(tries):
        order = rng.permutation(len(units))
        chosen, tot = [], 0
        for i in order:
            if tot + sizes[i] <= hi:
                chosen.append(i)
                tot += sizes[i]
            if tot >= target:
                break
        if lo <= tot <= hi and ok(chosen):
            err = abs(tot - target)
            if best is None or err < best_err:
                best, best_err = list(chosen), err
    if best is None:
        raise SystemExit("no split within bounds")
    return [units[i] for i in best]


def make_split(clips):
    rng = np.random.default_rng(SEED)
    N = len(clips)
    df = pd.DataFrame({"i": range(N), "expt": [c["expt_id"] for c in clips], "kid": [c["kid_id"] for c in clips]})
    split = np.array(["train"] * N, dtype=object)

    # val_exp: experiment groups linked by kids
    exps = sorted(df.expt.unique())
    edges = [(("e", a), ("e", b)) for _, g in df.groupby("kid") for a in g.expt.unique() for b in g.expt.unique() if a < b]
    groups = [sorted(n[1] for n in g) for g in components(edges, [("e", e) for e in exps])]
    gsize = [int(df.expt.isin(g).sum()) for g in groups]
    lo, hi = 0.04 * N, 0.06 * N
    cand = [i for i in range(len(groups)) if gsize[i] <= hi]
    chosen = pick([groups[i] for i in cand], [gsize[i] for i in cand], TARGET * N, rng, lo, hi,
                  ok=lambda ch: len(ch) >= 2 and max(gsize[cand[i]] for i in ch) <= 0.75 * sum(gsize[cand[i]] for i in ch))
    val_exp_expts = sorted(e for g in chosen for e in g)
    split[df.expt.isin(val_exp_expts)] = "val_exp"

    # val_kid: kids of the remaining experiments, every experiment keeps some train clips
    rest = df[split == "train"]
    kids = sorted(rest.kid.unique())
    ksize = [int((rest.kid == k).sum()) for k in kids]
    per_exp = rest.groupby("expt").size()

    def keeps_every_expt(ch):
        sel = rest[rest.kid.isin([kids[i] for i in ch])]
        return (sel.groupby("expt").size().reindex(per_exp.index, fill_value=0) < per_exp).all()
    chosen = pick(kids, ksize, TARGET * N, rng, lo, hi, ok=keeps_every_expt)
    split[df.kid.isin(chosen) & (split == "train")] = "val_kid"

    # val_chunk: units (clips linked by shared frames or a shared source chunk), ~5% per experiment
    rest_i = df.index[split == "train"]
    edges = []
    owner = {}
    for i in rest_i:
        for key in clips[i]["_frame_keys"]:
            if key in owner:
                edges.append((owner[key], i))
            owner[key] = i
        for sc in clips[i]["source_chunks"]:
            k2 = ("chunk", clips[i]["expt_id"], clips[i]["subject_id"], sc)
            if k2 in owner:
                edges.append((owner[k2], i))
            owner[k2] = i
    units = components(edges, list(rest_i))
    by_exp = collections.defaultdict(list)
    for un in units:
        by_exp[clips[un[0]]["expt_id"]].append(un)
    units_per_kid = collections.Counter(clips[un[0]]["kid_id"] for un in units)
    for e, us in sorted(by_exp.items()):
        us = [un for un in us if units_per_kid[clips[un[0]]["kid_id"]] > 1]
        n_e = sum(len(un) for un in by_exp[e])
        want = TARGET * N * n_e / len(rest_i)
        order = rng.permutation(len(us))
        tot = 0
        for j in order:
            if tot >= want:
                break
            if tot + len(us[j]) > 1.5 * want + 1:
                continue
            for i in us[j]:
                split[i] = "val_chunk"
            tot += len(us[j])
    return split, val_exp_expts


def main():
    print("loading utterances", flush=True)
    u = load_utterances()
    print("loading frames", flush=True)
    frames, meta = load_frames()
    clips, dropped = build_clips(u, frames, meta)
    print(f"{len(clips)} clips; dropped {dict(dropped)}", flush=True)
    split, val_exp_expts = make_split(clips)

    rows = []
    for c, sp in zip(clips, split):
        c["split"] = sp
        rows.append({k: c[k] for k in ("clip_id", "split", "expt_id", "subject_id", "kid_id", "tar", "t_start", "t_end",
                                       "cam_rate", "n_frames", "n_gaze", "coverage", "ref_type", "text", "text_en",
                                       "lang", "timing_note")}
                    | {"ref_words": "; ".join(c["ref_words"]), "pronoun_words": " ".join(c["pronoun_words"]),
                       "novel_words": " ".join(c["novel_words"]),
                       "frame_first": c["frames"][0]["frame_num"], "frame_last": c["frames"][-1]["frame_num"],
                       "source_chunks": " ".join(c["source_chunks"])})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "clips.csv", index=False)

    stats = {"clips": len(clips), "dropped": dict(dropped), "val_exp_experiments": [int(e) for e in val_exp_expts],
             "seed": SEED, "min_coverage": MIN_COVERAGE, "pronouns": sorted(PRONOUNS), "splits": {}}
    for sp in ["train", "val_chunk", "val_kid", "val_exp"]:
        t = tab[tab.split == sp]
        stats["splits"][sp] = {"clips": len(t), "clip_pct": round(100 * len(t) / len(tab), 2),
                               "frames": int(t.n_frames.sum()), "experiments": int(t.expt_id.nunique()),
                               "kids": int(t.kid_id.nunique()), "subjects": int(t.subject_id.nunique()),
                               "noun_clips": int((t.ref_type == "noun").sum()),
                               "pronoun_clips": int((t.ref_type == "pronoun").sum()),
                               "mean_frames": round(float(t.n_frames.mean()), 1),
                               "per_experiment": {int(k): int(v) for k, v in t.groupby("expt_id").size().items()}}
        with open(OUT / f"{sp}.json", "w") as f:
            f.write("[\n")
            recs = [c for c in clips if c["split"] == sp]
            for j, c in enumerate(recs):
                c = {k: v for k, v in c.items() if not k.startswith("_") and k != "split"}
                f.write(json.dumps(c, separators=(",", ":")) + (",\n" if j < len(recs) - 1 else "\n"))
            f.write("]\n")
    # leakage checks
    kid_sets = {sp: set(tab[tab.split == sp].kid_id) for sp in stats["splits"]}
    exp_sets = {sp: set(tab[tab.split == sp].expt_id) for sp in stats["splits"]}
    fk = collections.defaultdict(set)
    for c in clips:
        for key in c["_frame_keys"]:
            fk[key].add(c["split"])
    stats["checks"] = {
        "val_exp_kids_elsewhere": len(kid_sets["val_exp"] & (kid_sets["train"] | kid_sets["val_kid"] | kid_sets["val_chunk"])),
        "val_exp_expts_elsewhere": len(exp_sets["val_exp"] & (exp_sets["train"] | exp_sets["val_kid"] | exp_sets["val_chunk"])),
        "val_kid_kids_elsewhere": len(kid_sets["val_kid"] & (kid_sets["train"] | kid_sets["val_chunk"])),
        "val_kid_expts_missing_from_train": len(exp_sets["val_kid"] - exp_sets["train"]),
        "val_chunk_kids_missing_from_train": len(kid_sets["val_chunk"] - kid_sets["train"]),
        "frames_in_two_splits": sum(len(v) > 1 for v in fk.values()),
        "frames_in_two_clips": sum(1 for c in clips for _ in c["_frame_keys"]) - len(fk),
    }
    json.dump(stats, open(OUT / "statistics.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "splits"}, indent=1))
    for sp, s in stats["splits"].items():
        print(sp, {k: v for k, v in s.items() if k != "per_experiment"})


if __name__ == "__main__":
    main()
