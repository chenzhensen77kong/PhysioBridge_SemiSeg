"""Baseline anchoring, FiLM conditioning and event boundaries."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _distance_to_false(fg: np.ndarray) -> np.ndarray:
    """Exact 1-D Euclidean distance to the nearest false sample, with at least one such sample."""
    n = len(fg)
    i = np.arange(n, dtype=np.int64)
    left = np.maximum.accumulate(np.where(fg, -n, i))
    right = np.minimum.accumulate(np.where(fg, 2 * n, i)[::-1])[::-1]
    return np.minimum(i - left, right - i)


def _quality(fhr: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Keep the channel axis explicit to avoid silent [B,B,T] broadcasting."""
    if fhr.ndim != 3 or fhr.shape[1] != 1:
        raise ValueError("FHR must have shape [B,1,T]")
    if valid_mask is None:
        return torch.isfinite(fhr).float()
    if valid_mask.ndim == 2:
        valid_mask = valid_mask.unsqueeze(1)
    if valid_mask.shape != fhr.shape:
        raise ValueError("valid_mask must have shape [B,1,T] or [B,T]")
    mask = valid_mask.float()
    return torch.where(torch.isfinite(fhr) & torch.isfinite(mask) & (mask > 0), mask, 0.0)


def compute_dual_class_sdm(label: np.ndarray, max_dist: float = 64.0) -> np.ndarray:
    """Signed distances for acceleration and deceleration, positive inside each class."""
    if not np.isfinite(max_dist) or max_dist <= 0:
        raise ValueError("max_dist must be positive and finite")
    label_1d = np.asarray(label).reshape(-1)
    t_len = len(label_1d)
    sdms = np.empty((2, t_len), dtype=np.float32)

    for ch_idx, cls_id in enumerate((1, 2)):
        fg = label_1d == cls_id
        if not np.any(fg):
            sdms[ch_idx] = -1.0
        elif np.all(fg):
            sdms[ch_idx] = 1.0
        else:
            dist_in = _distance_to_false(fg)
            dist_out = _distance_to_false(~fg)
            sdms[ch_idx] = np.clip((dist_in - dist_out) / float(max_dist), -1.0, 1.0)
    return sdms


class EventDeconfoundedBaselineHead(nn.Module):
    """Estimate the baseline from weighted background samples and a bounded correction."""

    def __init__(
        self,
        in_ch: int,
        downsample_factor: int = 16,
        anchor_kernels: Tuple[int, ...] = (31, 61),
        bg_power: float = 2.0,
        detach_bg_weight: bool = True,
        max_residual_norm: float = 0.75,
        num_classes: int = 3,
        anchor_fallback: str = "bridge",
    ):
        """At 4 Hz, the two scales span 124 and 244 seconds. Corrections are bounded by 15 bpm."""
        super().__init__()
        self.downsample_factor = downsample_factor
        self.bg_power = bg_power
        self.detach_bg_weight = detach_bg_weight
        self.max_residual_norm = max_residual_norm
        if anchor_fallback not in ("coarse", "bridge", "robust"):
            raise ValueError("Unknown anchor fallback")
        self.anchor_fallback = anchor_fallback

        mid_ch = max(16, in_ch // 2)
        self.coarse_base_net = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=15, padding=7),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid_ch, 1, kernel_size=15, padding=7),
        )
        self.coarse_seg_net = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=5, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid_ch, num_classes, kernel_size=1),
        )

        self.anchor_kernels = anchor_kernels
        for idx, k in enumerate(anchor_kernels):
            assert k % 2 == 1, f"Expected an odd anchor width, got {k}"
            coords = torch.arange(k, dtype=torch.float32) - (k - 1) / 2.0
            sigma = k / 4.0
            kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
            kernel = kernel / kernel.sum()
            self.register_buffer(f"gauss_k_{idx}", kernel.view(1, 1, k))

        self.scale_logits = nn.Parameter(torch.zeros(len(anchor_kernels)))

        self.refine_net = nn.Sequential(
            nn.Conv1d(in_ch + 3, mid_ch, kernel_size=15, padding=7),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid_ch, 1, kernel_size=15, padding=7),
        )

        nn.init.zeros_(self.refine_net[-1].weight)
        nn.init.zeros_(self.refine_net[-1].bias)

    def _masked_multiscale_anchor(
        self,
        fhr: torch.Tensor,
        weight: torch.Tensor,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        """Use the coarse estimate where the signal has insufficient support."""
        # Accumulate weighted convolutions and sparse ratios in fp32 under autocast.
        with torch.autocast(device_type=fhr.device.type, enabled=False):
            weight = _quality(fhr, weight)
            fhr = torch.where(weight > 0, fhr.float(), 0.0)
            return self._anchor_fp32(fhr, weight, fallback.float())

    @staticmethod
    def _bridge(w, xw, coarse):
        """Interpolate across low-support regions using trusted 4 s background bins.

        With only one side in view, extend it. If neither side is present, use
        the supervised coarse baseline. No event label enters the forward pass.
        """
        trusted = w >= 0.5
        n = w.shape[-1]
        t = torch.arange(n, device=w.device).view(1, 1, -1)
        left = torch.where(trusted, t, -1).cummax(-1).values
        right = torch.where(trusted, t, n).flip(-1).cummin(-1).values.flip(-1)
        a = torch.where(left >= 0, left, right).clamp(0, n - 1)
        b = torch.where(right < n, right, left).clamp(0, n - 1)
        frac = ((t - a).float() / (b - a).clamp_min(1)).clamp(0, 1)

        # Smooth trusted bins over 20 s to limit the influence of an isolated beat.
        def sums(u):
            return F.avg_pool1d(u, 5, stride=1, padding=2)

        bg = sums(xw * trusted) / sums(w * trusted).clamp_min(1e-6)
        context = torch.lerp(bg.gather(2, a), bg.gather(2, b), frac)
        return torch.where((left >= 0) | (right < n), context, coarse)

    def _anchor_fp32(self, fhr, weight, fallback):
        orig_len = fhr.shape[-1]
        ds = self.downsample_factor
        if orig_len >= ds * 4:
            w_ds = F.avg_pool1d(weight, kernel_size=ds, stride=ds, ceil_mode=True)
            xw_ds = F.avg_pool1d(fhr * weight, kernel_size=ds, stride=ds, ceil_mode=True)
            fb_ds = F.avg_pool1d(fallback, kernel_size=ds, stride=ds, ceil_mode=True)
        else:
            w_ds, xw_ds, fb_ds = weight, fhr * weight, fallback

        if self.anchor_fallback in ("bridge", "robust"):
            fb_ds = self._bridge(w_ds, xw_ds, fb_ds)
        scale_anchors = []
        for idx, k in enumerate(self.anchor_kernels):
            kernel = getattr(self, f"gauss_k_{idx}").float()
            pad = k // 2
            num = F.conv1d(xw_ds, kernel, padding=pad)
            den = F.conv1d(w_ds, kernel, padding=pad)
            # When both Gaussian windows fall inside a trough, prefer background context.
            if self.anchor_fallback in ("bridge", "robust"):
                reliability = den.square() / (den.square() + 0.15**2)
            else:
                reliability = den / (den + 0.05)
            ratio = num / (den + 1e-6)
            anchor_s = reliability * ratio + (1.0 - reliability) * fb_ds
            scale_anchors.append(anchor_s)

        scale_w = F.softmax(self.scale_logits.float(), dim=0)
        anchor_ds = sum(w_s * a_s for w_s, a_s in zip(scale_w, scale_anchors))
        if self.anchor_fallback == "robust":
            # A long, confidently misclassified trough can fill both Gaussian windows.
            # Compare to the background-weighted median of the entire input window.
            # Guard only when at least 5% effective background mass is available.
            values, order = (xw_ds / w_ds.clamp_min(1e-6)).sort(-1)
            cum = w_ds.gather(-1, order).cumsum(-1)
            mass = cum[..., -1:]
            idx = (cum < 0.5 * mass).sum(-1, keepdim=True).clamp_max(w_ds.shape[-1] - 1)
            center = values.gather(-1, idx)
            # Offline soft gate centered at 15 bpm, temperature 2.5 bpm.
            guard = torch.sigmoid(((anchor_ds - center).abs() - 0.75) / 0.125)
            guard = guard * (mass >= 0.05 * w_ds.shape[-1])
            anchor_ds = torch.lerp(anchor_ds, center, guard)
        if anchor_ds.shape[-1] != orig_len:
            anchor = F.interpolate(anchor_ds, size=orig_len, mode="linear", align_corners=False)
        else:
            anchor = anchor_ds
        return anchor

    def forward(
        self,
        feat: torch.Tensor,
        fhr: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Inputs are decoder features [B,C,T], normalized FHR [B,1,T] and an observation mask."""
        valid_mask = _quality(fhr, valid_mask)
        fhr = torch.where(valid_mask > 0, fhr, 0.0)

        coarse_baseline = self.coarse_base_net(feat)
        coarse_logits = self.coarse_seg_net(feat)
        bg_prob = F.softmax(coarse_logits.float(), dim=1)[:, 0:1, :]

        bg_for_anchor = bg_prob.detach() if self.detach_bg_weight else bg_prob
        bg_weight = (bg_for_anchor.clamp(0.0, 1.0) * valid_mask.clamp_max(1.0)) ** self.bg_power

        anchor_baseline = self._masked_multiscale_anchor(fhr, bg_weight, coarse_baseline)

        residual = torch.where(valid_mask > 0, fhr - anchor_baseline, 0.0)
        refine_in = torch.cat([feat, residual, anchor_baseline, bg_weight], dim=1).to(feat.dtype)
        delta_base = self.max_residual_norm * torch.tanh(self.refine_net(refine_in))
        pred_baseline = anchor_baseline + delta_base

        return {
            "pred_baseline": pred_baseline,
            "coarse_baseline": coarse_baseline,
            "coarse_logits": coarse_logits,
            "anchor_baseline": anchor_baseline,
            "bg_weight": bg_weight,
        }


class DualClassSDMHead(nn.Module):
    """Predict two signed distance maps and use them to refine the three class logits."""

    def __init__(
        self,
        in_ch: int,
        num_classes: int = 3,
        use_geo_coupling: bool = True,
        init_geo_scale: float = 0.5,
    ):
        super().__init__()
        assert num_classes == 3, "Expected three classes"
        mid_ch = max(16, in_ch // 2)

        self.raw_seg_head = nn.Conv1d(in_ch, num_classes, kernel_size=1)
        self.sdm_head = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=5, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid_ch, 2, kernel_size=1),
            nn.Tanh(),
        )

        self.boundary_bias_net = nn.Sequential(
            nn.Conv1d(6, mid_ch, kernel_size=5, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid_ch, num_classes, kernel_size=1),
        )
        nn.init.zeros_(self.boundary_bias_net[-1].weight)
        nn.init.zeros_(self.boundary_bias_net[-1].bias)

        self.use_geo_coupling = use_geo_coupling
        if use_geo_coupling:
            self.geo_scale = nn.Parameter(torch.tensor(float(init_geo_scale)))
        else:
            self.register_parameter("geo_scale", None)

    def forward(self, seg_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        """seg_feat: [B, C, T]"""
        raw_logits = self.raw_seg_head(seg_feat)  # [B, 3, T]
        pred_sdm = self.sdm_head(seg_feat)  # [B, 2, T] (ch0=Acc, ch1=Dec)

        sdm_grad = F.pad(pred_sdm[:, :, 1:] - pred_sdm[:, :, :-1], (1, 0))
        bdry_prox = torch.exp(-4.0 * pred_sdm.abs())
        sdm_cue = torch.cat([pred_sdm, sdm_grad, bdry_prox], dim=1)  # [B, 6, T]

        learned_bias = self.boundary_bias_net(sdm_cue)  # [B, 3, T]

        if self.use_geo_coupling:
            sdm_acc = pred_sdm[:, 0:1, :]
            sdm_dec = pred_sdm[:, 1:2, :]
            sdm_norm = -torch.maximum(sdm_acc, sdm_dec)
            geo_bias = self.geo_scale * torch.cat([sdm_norm, sdm_acc, sdm_dec], dim=1)
        else:
            geo_bias = torch.zeros_like(raw_logits)

        seg_logits = raw_logits + learned_bias + geo_bias

        return {
            "seg_logits": seg_logits,
            "raw_logits": raw_logits,
            "pred_sdm": pred_sdm,
            "sdm_bias": learned_bias + geo_bias,
        }


class StructureFiLM1D(nn.Module):
    """Condition segmentation features on baseline residuals and first differences."""

    def __init__(self, feat_ch: int):
        super().__init__()
        mid_ch = max(16, feat_ch)
        self.net = nn.Sequential(
            nn.Conv1d(2, mid_ch, kernel_size=7, padding=3),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid_ch, feat_ch * 2, kernel_size=3, padding=1),
        )

    def forward(self, struct_2ch: torch.Tensor, seg_feat: torch.Tensor) -> torch.Tensor:
        gamma, beta = torch.chunk(self.net(struct_2ch), 2, dim=1)
        return seg_feat * (1.0 + torch.tanh(gamma)) + beta


class PhysioBridgeHead(nn.Module):
    """Joint baseline and event head at the original sampling rate."""

    def __init__(self, in_ch: int, use_geo_coupling: bool = True, anchor_fallback: str = "bridge"):
        super().__init__()
        self.baseline_head = EventDeconfoundedBaselineHead(
            in_ch=in_ch, anchor_fallback=anchor_fallback
        )
        self.struct_film = StructureFiLM1D(feat_ch=in_ch)
        self.seg_refine = nn.Sequential(
            nn.Conv1d(in_ch, in_ch, kernel_size=5, padding=4, dilation=2, bias=False),
            nn.BatchNorm1d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(in_ch),
            nn.SiLU(inplace=True),
        )
        self.dual_sdm_head = DualClassSDMHead(in_ch=in_ch, use_geo_coupling=use_geo_coupling)

    def forward(
        self,
        g1: torch.Tensor,
        fhr: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        base_out = self.baseline_head(g1, fhr, valid_mask=valid_mask)
        pred_baseline = base_out["pred_baseline"]

        valid = _quality(fhr, valid_mask) > 0
        residual = torch.where(valid, fhr - pred_baseline, 0.0)
        residual_deriv = F.pad(residual[:, :, 1:] - residual[:, :, :-1], (1, 0))
        struct_prior = torch.cat([residual, residual_deriv], dim=1).to(g1.dtype)

        seg_feat = self.seg_refine(self.struct_film(struct_prior, g1))
        seg_out = self.dual_sdm_head(seg_feat)

        return {
            **base_out,
            **seg_out,
        }
