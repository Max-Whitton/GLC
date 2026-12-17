"""Session audio for Gazelle clips (AUDIO.ENABLE, 2026-12-16).

Each index row has a session timestamp (AUDIO.TS_DIR/<split>.npz, from runs/audio/audio_index.py: data_jsons
`timestamp`, matched on subject tar + frame number). A clip's audio is the interval from its first frame's
timestamp to one frame after its last, shifted by AUDIO.OFFSET_SECONDS, read from the single WAV in
AUDIO.ROOT/<experiment>/<subject>/ (the layout of wsashawn's gazelle_speech_audio), mixed to mono and resampled to
16 kHz, zero-padded to AUDIO.MAX_SECONDS. Tubelet centers (mean time of each pair of sampled frames) are given in
seconds from the interval start, for the model's per-tubelet pooling. As in Shawn's loader, a clip with a missing
WAV, missing/irregular timestamps (a step <= 0 or > 0.1 s) or an interval outside the WAV gets valid=False and the
model skips fusion for it. Timestamps start near 30 s at frame 1 and the WAVs do NOT share that clock: each session
has its own offset (WAV time = session time + offset), read from AUDIO.OFFSETS_CSV (columns session, offset, use;
built by runs/audio/align_sessions.py + make_offsets.py from transcript utterances). Sessions missing from the CSV or
with use=0 get no audio. AUDIO.OFFSET_SECONDS is added on top (0 by default).
"""
import glob
import hashlib
import os
import wave
from math import gcd

import numpy as np
import torch

SR = 16000


def index_fingerprint(d):
    h = hashlib.sha256()
    for k in ("tar_path", "frame_num", "offset"):
        h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


def read_wav(path, begin, end):
    """Mono float32 at 16 kHz for [begin, end) seconds, or None if outside the file / unreadable."""
    try:
        with wave.open(path, "rb") as w:
            rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            start, stop = round(begin * rate), round(end * rate)
            if start < 0 or stop > n or stop <= start:
                return None
            w.setpos(start)
            raw = w.readframes(stop - start)
    except (wave.Error, EOFError, OSError):
        return read_wav_sf(path, begin, end)
    if width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    elif width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    else:  # 24-bit
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        x = ((b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)) << 8 >> 8)
        x = x.astype(np.float32) / 8388608
    x = x.reshape(-1, ch).mean(1)
    if len(x) != stop - start:
        return None
    return resample(x, rate)


def read_wav_sf(path, begin, end):
    try:
        import soundfile as sf
    except ImportError:
        return None
    try:
        with sf.SoundFile(path) as f:
            rate = f.samplerate
            start, stop = round(begin * rate), round(end * rate)
            if start < 0 or stop > len(f) or stop <= start:
                return None
            f.seek(start)
            x = f.read(stop - start, dtype="float32", always_2d=True).mean(1)
    except (OSError, RuntimeError):
        return None
    return resample(x, rate) if len(x) == stop - start else None


def resample(x, rate):
    if rate == SR:
        return x.astype(np.float32)
    from scipy.signal import resample_poly
    g = gcd(SR, rate)
    return resample_poly(x, SR // g, rate // g).astype(np.float32)


def load_offsets(cfg):
    """{session stem: offset seconds} for usable sessions; None if AUDIO.OFFSETS_CSV is unset (global offset only)."""
    path = cfg.AUDIO.OFFSETS_CSV
    if not path:
        return None
    import csv
    with open(path) as f:
        return {r["session"]: float(r["offset"]) for r in csv.DictReader(f) if int(r["use"])}


def session_offset(offsets, stem, extra):
    if offsets is None:
        return extra
    o = offsets.get(stem)
    return None if o is None else o + extra


class Audio:
    def __init__(self, cfg, split_name, index):
        a = np.load(os.path.join(cfg.AUDIO.TS_DIR, f"{split_name}.npz"))
        if str(a["fingerprint"]) != index_fingerprint(index):
            raise ValueError(f"{cfg.AUDIO.TS_DIR}/{split_name}.npz does not match the index; rerun runs/audio/audio_index.py")
        self.ts = a["timestamp"]
        self.tars = [_stem(p) for p in index["tar_path"]]
        self.root = cfg.AUDIO.ROOT
        self.offset = cfg.AUDIO.OFFSET_SECONDS
        self.offsets = load_offsets(cfg)
        self.max_len = int(round(cfg.AUDIO.MAX_SECONDS * SR))
        self._wav = {}

    def wav_path(self, tar_id):
        if tar_id not in self._wav:
            m = sorted(glob.glob(os.path.join(self.root, self.tars[tar_id], "*.wav")) +
                       glob.glob(os.path.join(self.root, self.tars[tar_id], "*.WAV")))
            self._wav[tar_id] = m[0] if len(m) == 1 else None
        return self._wav[tar_id]

    def clip(self, tar_id, span_rows, sampled_rows):
        """span_rows: index rows of every frame the clip covers, in order (v1: contiguous; v2: the sampled frames,
        8 apart); sampled_rows: the model's input frames (even count). -> dict of tensors."""
        off = session_offset(self.offsets, self.tars[tar_id], self.offset)
        path = self.wav_path(tar_id) if off is not None else None
        return cut(path, self.ts[span_rows], self.ts[sampled_rows], off or 0.0, self.max_len)


class AudioTable:
    """Timestamps by subject tar + frame number (gazelle/audio_ts/frame_ts.npz), for tools that pick clips by
    frame number rather than index row (tools/glc_gazelle_paths.py)."""

    def __init__(self, cfg, table=None):
        table = table or os.path.join(os.path.dirname(cfg.AUDIO.TS_DIR.rstrip("/")), "frame_ts.npz")
        t = np.load(table)
        self._where = {str(k): i for i, k in enumerate(t["tars"])}
        self._ptr, self._fn, self._ts = t["ptr"], t["frame_num"], t["timestamp"]
        self.root, self.offset = cfg.AUDIO.ROOT, cfg.AUDIO.OFFSET_SECONDS
        self.offsets = load_offsets(cfg)
        self.max_len = int(round(cfg.AUDIO.MAX_SECONDS * SR))
        self._wav = {}

    def times(self, tar, frame_nums):
        k = self._where.get(_stem(tar))
        out = np.full(len(frame_nums), np.nan)
        if k is None:
            return out
        fn, ts = self._fn[self._ptr[k]:self._ptr[k + 1]], self._ts[self._ptr[k]:self._ptr[k + 1]]
        pos = np.searchsorted(fn, frame_nums).clip(max=len(fn) - 1)
        ok = fn[pos] == frame_nums
        out[ok] = ts[pos[ok]]
        return out

    def wav_path(self, tar):
        stem = _stem(tar)
        if stem not in self._wav:
            m = sorted(glob.glob(os.path.join(self.root, stem, "*.wav")) + glob.glob(os.path.join(self.root, stem, "*.WAV")))
            self._wav[stem] = m[0] if len(m) == 1 else None
        return self._wav[stem]

    def clip(self, tar, span_frame_nums, sampled_frame_nums):
        """tar: path relative to the frames dir (experiment_<e>/<subject>.tar)."""
        off = session_offset(self.offsets, _stem(tar), self.offset)
        path = self.wav_path(tar) if off is not None else None
        return cut(path, self.times(tar, np.asarray(span_frame_nums)),
                   self.times(tar, np.asarray(sampled_frame_nums)), off or 0.0, self.max_len)


def _stem(tar):
    """'frames/experiment_<e>/<subject>.tar' or 'experiment_<e>/<subject>.tar' -> 'experiment_<e>/<subject>'"""
    s = os.path.splitext(str(tar))[0]
    return s[len("frames/"):] if s.startswith("frames/") else s


def cut(path, t, t_sampled, offset, max_len):
    """Audio of the interval [t[0], t[-1] + one step) + offset; tubelet centers from t_sampled (even count)."""
    n_tub = len(t_sampled) // 2
    out = dict(wave=torch.zeros(max_len), length=torch.tensor(0), centers=torch.zeros(n_tub), valid=torch.tensor(False))
    if path is None or not np.isfinite(t).all() or not np.isfinite(t_sampled).all():
        return out
    dt = np.diff(t)
    step = float(np.median(dt)) if len(dt) else 1 / 30
    if len(dt) and ((dt <= 0).any() or (dt > max(0.1, 1.5 * step)).any()):
        return out
    begin, end = t[0] + offset, t[-1] + step + offset
    if not 0.2 <= end - begin <= max_len / SR:
        return out
    x = read_wav(path, begin, end)
    if x is None or not np.isfinite(x).all():
        return out
    x = x[:max_len]
    out["wave"][:len(x)] = torch.from_numpy(x)
    out["length"] = torch.tensor(len(x))
    out["centers"] = torch.from_numpy((t_sampled[:2 * n_tub].reshape(n_tub, 2).mean(1) - t[0]).astype(np.float32))
    out["valid"] = torch.tensor(True)
    return out


def build(cfg, split_name, index):
    return Audio(cfg, split_name, index) if cfg.AUDIO.ENABLE else None
