"""Frozen USAD2-Base audio encoder and CSTS-style audio-visual fusion for GLC_VJEPA (2026-12-16).

Ported from wsashawn's gaze_audio branch feature/gazelle-vjepa-usad2 (slowfast/models/gazelle_audio.py, commit
2cfb9c6), itself after CSTS (Lai et al., ECCV 2024). Changes from his version:
  - the gate starts at AUDIO.GATE_INIT (default 0), so a new model starts as the model without audio (like
    face_proj), and the decoder can come from a GLC / earlier checkpoint unchanged;
  - clips without valid audio are masked by multiplying the update by 0, not torch.where, so every fusion
    parameter is in the graph of every batch (DDP needs no find_unused_parameters);
  - no contrastive (NCE) heads.

USAD2-Base (MIT-SLS, CC BY-NC-SA 4.0) is loaded from the pinned snapshot in AUDIO.DIR (sha-256 checked); its two
code files are executed from there, as in Shawn's loader. Needs torchaudio (kaldi fbank): envs/audio-overlay.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

REVISION = "087094b41e11f530cb1d897341c2af283ea5fbcf"
FILES = {
    "usad_model.py": "16a2ac03e96585d2bff155ae7157b2471fc758e8f0f94c683435c4ef93864afd",
    "usad_modules.py": "a15587c1659a25469a5f42bbbdbf3807c87bcd62a0fdda279246f9feaf1d332b",
    "config.json": "202b1bcb578980b8d747453fcbaaecc77a59cf6c33db5fa7ce9c39e7d9b02525",
    "model.safetensors": "e761017608064a04b6bd7d8a9aab3303bf1dd66c0f85c668e95d68a4d767b1d3",
}


def _verify(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2 ** 20), b""):
            h.update(block)
    if h.hexdigest() != FILES[Path(path).name]:
        raise ValueError(f"USAD checksum mismatch: {path}")


def load_usad(directory):
    from safetensors.torch import load_file

    root = Path(directory)
    for name in FILES:
        _verify(root / name)
    config = SimpleNamespace(**json.loads((root / "config.json").read_text()))
    package = "_glc_usad_" + REVISION
    for stem in ("usad_modules", "usad_model"):
        fullname = package + "." + stem
        if fullname not in sys.modules:
            spec = importlib.util.spec_from_file_location(fullname, root / (stem + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[fullname] = module
            spec.loader.exec_module(module)
    model = sys.modules[package + ".usad_model"].UsadModel(config)
    state = load_file(str(root / "model.safetensors"))
    model.load_state_dict({k.split("model.", 1)[-1]: v for k, v in state.items()}, strict=True)
    return model


def align_audio(tokens, padding, centers):
    """Pool USAD's 50 Hz tokens (B, N, C) to the nearest tubelet center (B, T) in clip seconds -> (B, T, C),
    and whether every tubelet got at least one token (B,)."""
    times = torch.arange(tokens.size(1), device=tokens.device) * 0.02 + 0.0225
    nearest = (times[None, :, None] - centers[:, None]).abs().argmin(-1)  # (B, N)
    bins = torch.arange(centers.size(1), device=tokens.device)
    select = (nearest[:, :, None] == bins) & ~padding[:, :, None]
    weights = select.transpose(1, 2).float()  # (B, T, N)
    count = weights.sum(-1, keepdim=True)
    pooled = (weights / count.clamp_min(1)) @ tokens.float().masked_fill(padding[..., None], 0)
    return pooled, (count.squeeze(-1) > 0).all(1)


class AudioFusion(nn.Module):
    """Learned mix of USAD's hidden layers, pooled per tubelet; same-time spatial attention (each tubelet's video
    tokens + its audio token) and temporal attention (T video + T audio tokens); gated residual on the video tokens."""

    def __init__(self, dim=768, audio_dim=768, layers=12, time_steps=4, heads=8, dropout=0.0, gate_init=0.0):
        super().__init__()
        self.dropout = dropout
        self.layer_logits = nn.Parameter(torch.zeros(layers))
        self.project = nn.Sequential(nn.LayerNorm(audio_dim), nn.Linear(audio_dim, dim))
        self.time = nn.Parameter(torch.randn(1, time_steps, dim) * .02)
        self.modality = nn.Parameter(torch.randn(2, dim) * .02)
        self.spatial = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0., activation="gelu",
                                                  batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0., activation="gelu",
                                                   batch_first=True, norm_first=True)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, local, hidden_states, padding, centers, valid):
        """local (B, T*h*w, C) video tokens (no global token); hidden_states: list of (B, N, Ca);
        padding (B, N) True = pad; centers (B, T) s; valid (B,) bool. -> fused local, keep (B,)"""
        b, n, c = local.shape
        t = centers.size(1)
        states = torch.stack([h.float() for h in hidden_states], 0)
        mixed = (states * self.layer_logits.softmax(0)[:, None, None, None]).sum(0)
        pooled, covered = align_audio(mixed, padding, centers)
        keep = valid & covered
        if self.training and self.dropout:
            keep = keep & (torch.rand(b, device=local.device) >= self.dropout)
        a = self.project(pooled.to(local.dtype)) + self.time + self.modality[1]
        v = local.reshape(b, t, n // t, c) + (self.time + self.modality[0]).unsqueeze(2)
        spatial = self.spatial(torch.cat((v, a.unsqueeze(2)), 2).flatten(0, 1))
        spatial = spatial[:, :-1].reshape_as(v)
        v_weight, _ = self.temporal(torch.cat((v.mean(2), a), 1)).chunk(2, dim=1)
        update = (spatial * v_weight.unsqueeze(2)).reshape_as(local)
        return local + (self.gate * keep.to(local.dtype)[:, None, None]) * update.to(local.dtype), keep
