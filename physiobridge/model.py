"""Wavelet and Transformer backbone. Inputs: normalized FHR [B,1,T], optional binary observation mask."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .heads import PhysioBridgeHead

PRESETS = {"compact": (8, 16, 24, 32), "full": (32, 64, 128, 256)}


def fill_missing(fhr, valid_mask=None):
    """Interpolate from observed neighbours only. Edge gaps use nearest, empty rows use 140 bpm."""
    if fhr.ndim != 3 or fhr.size(1) != 1 or fhr.size(2) < 64 or not fhr.is_floating_point():
        raise ValueError("Input must be normalized floating-point FHR [B,1,T] with T >= 64")
    ok = torch.isfinite(fhr)
    if valid_mask is not None:
        if valid_mask.ndim == 2:
            valid_mask = valid_mask[:, None]
        if valid_mask.shape != fhr.shape:
            raise ValueError("Mask must have shape [B,1,T] or [B,T]")
        ok = ok & torch.isfinite(valid_mask) & (valid_mask > 0)
    x = torch.where(ok, fhr, 0.0)
    n = x.size(-1)
    t = torch.arange(n, device=x.device).view(1, 1, -1)
    left = torch.where(ok, t, -1).cummax(-1).values
    right = torch.where(ok, t, n).flip(-1).cummin(-1).values.flip(-1)
    a = torch.where(left >= 0, left, right).clamp(0, n - 1)
    b = torch.where(right < n, right, left).clamp(0, n - 1)
    frac = ((t - a).float() / (b - a).clamp_min(1)).clamp(0, 1)
    return torch.lerp(x.gather(2, a), x.gather(2, b), frac.to(x.dtype)), ok


class DWT(nn.Module):
    """Four-tap Daubechies filters (db2, two vanishing moments)."""

    def __init__(self, channels):
        super().__init__()
        r = math.sqrt(3)
        lo = torch.tensor([1 + r, 3 + r, 3 - r, 1 - r]) / (4 * math.sqrt(2))
        hi = lo.flip(0) * torch.tensor([1, -1, 1, -1])
        self.register_buffer("filters", torch.stack((lo, hi))[:, None].repeat(channels, 1, 1))
        self.channels = channels

    def forward(self, x):
        y = F.conv1d(F.pad(x, (1, 2), mode="reflect"), self.filters, stride=2, groups=self.channels)
        return y[:, ::2], y[:, 1::2]


def block(i, o, d=1):
    return nn.Sequential(
        nn.Conv1d(i, o, 5, padding=2 * d, dilation=d, bias=False),
        nn.BatchNorm1d(o),
        nn.SiLU(),
        nn.Conv1d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm1d(o),
        nn.SiLU(),
    )


class DetailGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv1d(2 * c, c, 3, padding=1, bias=False),
            nn.BatchNorm1d(c),
            nn.SiLU(),
            nn.Conv1d(c, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, a, d):
        return d * (1 + self.gate(torch.cat((a, d), 1)))


class PhysioBridgeNet(nn.Module):
    """Single-channel PhysioBridge-SemiSeg. The compact preset is the paper configuration."""

    def __init__(self, preset="compact", use_geo_coupling=True, anchor_fallback="bridge"):
        super().__init__()
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}")
        self.preset = preset
        self.use_geo_coupling = use_geo_coupling
        self.dims = dims = PRESETS[preset]
        self.head_channels = 16 if preset == "compact" else 32
        self.stem = block(1, dims[0])
        self.dwt = nn.ModuleList(DWT(d) for d in dims)
        self.gates = nn.ModuleList(DetailGate(d) for d in dims)
        self.enc = nn.ModuleList(block(a, b) for a, b in zip(dims, (*dims[1:], dims[-1])))
        c = dims[-1]
        layer = nn.TransformerEncoderLayer(c, 8, 2 * c, 0.1, batch_first=True, activation="gelu")
        self.temporal_tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.concept_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, 64), nn.SiLU(), nn.Linear(64, 5)
        )
        self.ups = nn.ModuleList(
            nn.ConvTranspose1d(a, b, 4, stride=2, padding=1)
            for a, b in zip((c, *dims[::-1][:-1]), dims[::-1])
        )
        self.decs = nn.ModuleList(block(2 * d, d) for d in dims[::-1])
        self.to_head = (
            nn.Identity()
            if dims[0] == self.head_channels
            else nn.Conv1d(dims[0], self.head_channels, 1, bias=False)
        )
        self.head = PhysioBridgeHead(self.head_channels, use_geo_coupling, anchor_fallback)

    def forward(self, fhr, valid_mask=None):
        clean, observed = fill_missing(fhr, valid_mask)
        x = self.stem(clean)
        skips = []
        for dwt, gate, enc in zip(self.dwt, self.gates, self.enc):
            low, detail = dwt(x)
            skips.append((gate(low, detail), x.size(-1)))
            x = enc(low)
        z = self.temporal_tf(x.transpose(1, 2)).transpose(1, 2)
        x = z
        for up, dec, (detail, length) in zip(self.ups, self.decs, reversed(skips)):
            x = up(x)[..., :length]
            detail = detail.repeat_interleave(2, dim=-1)[..., :length]
            x = dec(torch.cat((x, detail), dim=1))
        out = self.head(self.to_head(x), clean, valid_mask=observed)
        out.update(
            pred_concepts=self.concept_head(z),
            latent_global=F.normalize(z.mean(-1), dim=1),
            valid_mask=observed,
        )
        return out

    def parameter_counts(self):
        def count(m):
            return sum(p.numel() for p in m.parameters())

        return dict(
            total=count(self),
            head=count(self.head),
            projection=count(self.to_head),
            baseline_head=count(self.head.baseline_head),
            sdm_head=count(self.head.dual_sdm_head),
        )

    @torch.inference_mode()
    def predict_bpm(self, bpm, valid_mask=None):
        """BPM input, retaining the original quality mask in the output. No automatic event filtering."""
        if self.training:
            raise RuntimeError("Call model.eval() before predict_bpm().")
        if bpm.ndim == 1:
            bpm = bpm[None]
        if bpm.ndim == 2:
            bpm = bpm[:, None]
        valid = torch.isfinite(bpm) & (bpm >= 50) & (bpm <= 220)
        if valid_mask is not None:
            if valid_mask.ndim == 1:
                valid_mask = valid_mask[None]
            if valid_mask.ndim == 2:
                valid_mask = valid_mask[:, None]
            if valid_mask.shape != bpm.shape:
                raise ValueError("Observation mask does not align with FHR")
            valid &= torch.isfinite(valid_mask) & (valid_mask > 0)
        out = self((bpm.float() - 140.0) / 20.0, valid)
        return dict(
            baseline_bpm=out["pred_baseline"] * 20 + 140,
            event_probabilities=out["seg_logits"].softmax(1),
            event_labels=out["seg_logits"].argmax(1).masked_fill(~valid[:, 0], -1),
            sdm=out["pred_sdm"],
            valid_mask=valid,
        )


MODEL = dict(preset="compact", use_geo_coupling=True, anchor_fallback="bridge")
FORMAT = "physiobridge-semiseg-v1"


def load_student(path, device="cpu"):
    """Read a Full student trained here or a representative paper checkpoint."""
    cp = torch.load(Path(path), map_location="cpu", weights_only=True)
    if (
        cp.get("format") not in {FORMAT, "stage20-v1"}
        or cp.get("arm") != "Full"
        or cp.get("role") != "student"
        or cp.get("model") != MODEL
    ):
        raise ValueError("Expected a PhysioBridge-SemiSeg Full student checkpoint")
    net = PhysioBridgeNet(**MODEL)
    net.load_state_dict(cp["state"], strict=True)
    return net.to(device).eval()
