"""Masked objectives for the student. SDM order is always acceleration, deceleration."""

from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .heads import _quality, compute_dual_class_sdm


def sdm_targets(labels, observed, limit=64):
    """Distance transforms are independent across gaps. Do not infer edges from missing labels."""
    labels = np.asarray(labels).reshape(-1)
    ok = np.asarray(observed, dtype=bool).reshape(-1)
    if len(ok) != len(labels) or not np.isin(labels[ok], [0, 1, 2]).all():
        raise ValueError("Expected matching lengths and observed labels in {0,1,2}")
    y = np.zeros((2, len(labels)), np.float32)
    keep = ok.copy()
    changes = np.flatnonzero(np.diff(np.r_[False, ok, False]))
    for a, b in changes.reshape(-1, 2):
        y[:, a:b] = compute_dual_class_sdm(labels[a:b], max_dist=limit)
        # True distance near an unobserved gap is censored. Omit the ambiguous margin.
        if a > 0:
            keep[a : min(a + limit, b)] = False
        if b < len(labels):
            keep[max(a, b - limit) : b] = False
    return y, keep[None]


def masked_mean(value, valid):
    mask = valid.bool().expand_as(value)
    return torch.where(mask, value.float(), 0.0).sum() / mask.sum().clamp_min(1)


def smoothness(x, valid):
    x = torch.where(valid, x.float(), 0.0)
    m = valid[..., 1:] & valid[..., :-1]
    v = x.diff(dim=-1)
    return masked_mean(v.square(), m) + 2 * masked_mean(
        v.diff(dim=-1).square(), m[..., 1:] & m[..., :-1]
    )


def concept_loss(o, batch):
    loss = F.smooth_l1_loss(o["pred_concepts"].float(), batch["concept"][:, :5], reduction="none")
    return masked_mean(loss, batch["m"].any(-1))


def supervised(o, batch, class_weights=None):
    """Balance only the auxiliary classifier and the two baseline regressions on L."""
    mask = batch["m"].bool() & o["valid_mask"]
    ok = mask & batch["bv"].bool() & batch["base"].isfinite()
    y = torch.where(mask[:, 0], batch["y"].long(), 0)
    ref = torch.where(ok, batch["base"], 0.0)
    logits = o["seg_logits"].float()
    truth = F.one_hot(y, 3).transpose(1, 2)
    axes = (0, 2)

    def dice_loss(v):
        p = v.float().softmax(1)
        return (
            1
            - (
                (2 * (p * truth * mask).sum(axes) + 1e-5) / (((p + truth) * mask).sum(axes) + 1e-5)
            ).mean()
        )

    dice = dice_loss(logits)

    def ce(v):
        return masked_mean(F.cross_entropy(v.float(), y, reduction="none"), mask[:, 0])

    weights = torch.ones_like(ref) if class_weights is None else class_weights[y][:, None]

    def weighted_mean(values, valid):
        w = torch.where(valid, weights, 0.0)
        return (w * values).sum() / w.sum().clamp_min(1.0)

    def reg(v):
        return weighted_mean(F.smooth_l1_loss(v.float(), ref, reduction="none"), ok)

    coarse = o["coarse_logits"].float()
    coarse_ce = weighted_mean(F.cross_entropy(coarse, y, reduction="none")[:, None], mask)
    if batch["sd"].shape != o["pred_sdm"].shape or batch["sd"].shape[1] != 2:
        raise ValueError("Expected two distinct SDM channels")
    dmask = batch["sm"] & mask
    distance = masked_mean(
        (o["pred_sdm"].float() - torch.where(dmask, batch["sd"], 0.0)).abs(), dmask
    )
    terms = dict(
        ce=ce(logits),
        dice=dice,
        baseline=reg(o["pred_baseline"]),
        coarse_ce=coarse_ce,
        coarse_base=reg(o["coarse_baseline"]),
        sdm=distance,
        concepts=concept_loss(o, batch),
        kin=smoothness(o["pred_baseline"], mask),
    )
    total = (
        0.5 * (terms["ce"] + dice)
        + terms["baseline"]
        + 0.5 * distance
        + 0.2 * (terms["coarse_ce"] + terms["coarse_base"])
        + 0.1 * terms["concepts"]
        + 0.2 * terms["kin"]
    )
    if class_weights is not None:
        terms["coarse_dice"] = dice_loss(coarse)
        total = total + 0.2 * terms["coarse_dice"]
    return total, terms


def overlap_loss(base, sdm, mask, offsets):
    """All A views followed by all B views. B[0] coincides with A[offset]."""
    n = len(offsets)
    if (
        base.shape != mask.shape
        or base.shape[:2] != (2 * n, 1)
        or sdm.shape != (2 * n, 2, base.size(-1))
    ):
        raise ValueError("Mismatched pair batch or channels")
    t = base.shape[-1]
    idx = torch.arange(t, device=base.device)[None, None, :] + offsets[:, None, None]
    valid = (idx >= 0) & (idx < t)
    idx = idx.clamp(0, t - 1)
    valid = valid & mask[:n].gather(2, idx) & mask[n:]
    b = F.smooth_l1_loss(base[:n].gather(2, idx), base[n:], reduction="none")
    # Acc and Dec are gathered independently. Both use the same physical time coordinate.
    s = (sdm[:n].gather(2, idx.expand(-1, 2, -1)) - sdm[n:]).abs()
    return masked_mean(b, valid) + masked_mean(s, valid)


class SustainedPhysiologicalClosedLoopLoss(nn.Module):
    """Penalize background predictions during sustained deviations and inconsistent event signs."""

    def __init__(
        self,
        sample_rate_hz: int = 4,
        sustained_sec: float = 15.0,
        pointwise_threshold_bpm: float = 15.0,
        sustained_mean_threshold_bpm: float = 10.0,
        onset_margin_bpm: float = 5.0,
        duration_gate_center: float = 0.65,
        duration_gate_temp: float = 0.10,
        envelope_mode: str = "sustained",
        detach_baseline: bool = False,
        corridor_dec_weight: float = 1.0,
        corridor_acc_weight: float = 0.5,
        dir_dec_weight: float = 1.0,
        dir_acc_weight: float = 1.0,
        fhr_mean: float = 140.0,
        fhr_std: float = 20.0,
    ):
        super().__init__()
        assert envelope_mode in ("sustained", "pointwise", "none"), (
            f"Unknown envelope mode {envelope_mode}"
        )
        self.window_size = max(1, int(round(sample_rate_hz * sustained_sec)))
        self.pointwise_threshold_bpm = pointwise_threshold_bpm
        self.sustained_mean_threshold_bpm = sustained_mean_threshold_bpm
        self.onset_margin_bpm = onset_margin_bpm
        self.duration_gate_center = duration_gate_center
        self.duration_gate_temp = duration_gate_temp
        self.envelope_mode = envelope_mode
        self.detach_baseline = detach_baseline

        self.corridor_dec_weight = corridor_dec_weight
        self.corridor_acc_weight = corridor_acc_weight
        self.dir_dec_weight = dir_dec_weight
        self.dir_acc_weight = dir_acc_weight

        self.fhr_mean = fhr_mean
        self.fhr_std = fhr_std

    def _window_sum(self, x: torch.Tensor) -> torch.Tensor:
        """Sliding sum with length-preserving padding for even and odd kernel sizes."""
        x = x.float()
        w = self.window_size
        if w <= 1:
            return x
        pad_left = (w - 1) // 2
        pad_right = w - 1 - pad_left
        x_pad = F.pad(x, (pad_left, pad_right), mode="constant", value=0.0)
        return F.avg_pool1d(x_pad, kernel_size=w, stride=1, padding=0) * float(w)

    def _compute_sustained_envelope(
        self,
        dev_nonneg: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Use observed samples for the mean and the whole window for the duration gate."""
        w = float(self.window_size)
        valid_mask = _quality(dev_nonneg, valid_mask)
        dev_nonneg = torch.where(valid_mask > 0, dev_nonneg.float(), 0.0)
        valid_sum = self._window_sum(valid_mask)
        sust_mean = self._window_sum(dev_nonneg * valid_mask) / (valid_sum + 1e-6)

        soft_exceed = torch.sigmoid((dev_nonneg - self.onset_margin_bpm) / 2.0) * valid_mask
        dur_fraction = self._window_sum(soft_exceed) / w
        dur_gate = torch.sigmoid(
            (dur_fraction - self.duration_gate_center) / self.duration_gate_temp
        )
        return sust_mean, dur_gate

    def forward(
        self,
        fhr_bpm: torch.Tensor,
        pred_base_norm: torch.Tensor,
        seg_probs: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compare FHR in bpm to the predicted normalized baseline, with one mask per window."""
        if pred_base_norm.shape != fhr_bpm.shape or seg_probs.shape != (
            fhr_bpm.shape[0],
            3,
            fhr_bpm.shape[-1],
        ):
            raise ValueError("Expected matching [B,1,T] signal/baseline and [B,3,T] probabilities")
        base_in = pred_base_norm.detach() if self.detach_baseline else pred_base_norm
        valid_mask = _quality(fhr_bpm, valid_mask)
        finite = torch.isfinite(base_in) & torch.isfinite(seg_probs).all(1, keepdim=True)
        valid_mask = torch.where(finite, valid_mask, 0.0)
        valid = valid_mask > 0
        # Zero invalid samples before nonlinear ops: multiplying NaN by a zero weight is unsafe.
        base_in = torch.where(valid, base_in.float(), 0.0)
        pred_base_bpm = base_in * self.fhr_std + self.fhr_mean
        diff = torch.where(valid, fhr_bpm.float(), self.fhr_mean) - pred_base_bpm
        probs = torch.where(valid, seg_probs.float(), 0.0)
        p_norm, p_acc, p_dec = probs.split(1, dim=1)
        # A completely empty mask yields a differentiable zero without a GPU-to-host sync.
        mask_sum = valid_mask.sum()

        pos_dev = F.relu(diff)
        neg_dev = F.relu(-diff)

        if self.envelope_mode == "sustained":
            sust_pos, gate_pos = self._compute_sustained_envelope(pos_dev, valid_mask)
            sust_neg, gate_neg = self._compute_sustained_envelope(neg_dev, valid_mask)
            corr_acc_map = (
                p_norm
                * gate_pos
                * F.relu(sust_pos - self.sustained_mean_threshold_bpm).pow(2)
                / 100.0
            )
            corr_dec_map = (
                p_norm
                * gate_neg
                * F.relu(sust_neg - self.sustained_mean_threshold_bpm).pow(2)
                / 100.0
            )
        elif self.envelope_mode == "pointwise":
            corr_acc_map = p_norm * F.relu(pos_dev - self.pointwise_threshold_bpm).pow(2) / 100.0
            corr_dec_map = p_norm * F.relu(neg_dev - self.pointwise_threshold_bpm).pow(2) / 100.0
        else:
            corr_acc_map = torch.zeros_like(p_norm)
            corr_dec_map = torch.zeros_like(p_norm)

        dir_acc_map = p_acc * neg_dev / 10.0
        dir_dec_map = p_dec * pos_dev / 10.0

        denom = mask_sum.clamp_min(1e-6)
        loss_corr_dec = (corr_dec_map * valid_mask).sum() / denom
        loss_corr_acc = (corr_acc_map * valid_mask).sum() / denom
        loss_dir_dec = (dir_dec_map * valid_mask).sum() / denom
        loss_dir_acc = (dir_acc_map * valid_mask).sum() / denom

        total_loss = (
            self.corridor_dec_weight * loss_corr_dec
            + self.corridor_acc_weight * loss_corr_acc
            + self.dir_dec_weight * loss_dir_dec
            + self.dir_acc_weight * loss_dir_acc
        )

        return {
            "loss": total_loss,
            "corridor_dec": loss_corr_dec,
            "corridor_acc": loss_corr_acc,
            "dir_dec": loss_dir_dec,
            "dir_acc": loss_dir_acc,
        }


def unsupervised(o, teacher_logits, batch, offsets, criterion):
    """Only the pseudo-label cross-entropy is gated by teacher confidence."""
    mask = batch["m"] & o["valid_mask"]
    logits = o["seg_logits"].float()
    confidence, labels = teacher_logits.detach().float().softmax(1).max(1)
    thresholds = logits.new_tensor([0.97, 0.90, 0.80])
    accepted = mask[:, 0] & (confidence >= thresholds[labels])
    safe = torch.where(accepted[:, None], logits, 0.0)
    pseudo = masked_mean(F.cross_entropy(safe, labels, reduction="none"), accepted)
    base, sdm = o["pred_baseline"].float(), o["pred_sdm"].float()
    phys = criterion(batch["x"] * 20 + 140, base, logits.softmax(1), mask)["loss"]
    kin = smoothness(base, mask) + smoothness(sdm, mask)
    overlap = overlap_loss(base, sdm, mask, offsets)
    desc = concept_loss(o, batch)
    return 0.4 * pseudo + 0.3 * phys + 0.1 * desc + 0.2 * kin + 0.5 * overlap
