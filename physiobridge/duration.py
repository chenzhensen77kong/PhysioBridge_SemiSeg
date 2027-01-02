"""Duration regularization for three-class FHR segmentation at 4 Hz.

Use python demo.py to run a synthetic example on CPU.
No recordings or pretrained weights are needed.
"""

import math

import numpy as np
import torch
from torch.nn import functional as F


def complete_lengths(windows):
    """Collect complete acceleration and deceleration lengths for one record.

    Each labeled training window supplies (start_sample, labels, observed).
    Offsets are zero-based. Labels 0, 1 and 2 denote background, acceleration
    and deceleration. Missing points and conflicting labels censor adjacent runs.
    """
    windows = list(windows)
    lengths = ([], [])
    if not windows:
        return lengths
    size = max(start + len(y) for start, y, mask in windows)
    state = np.full(size, -2, dtype=np.int8)  # unseen -2, unusable -1
    for start, labels, observed in windows:
        y, mask = np.asarray(labels), np.asarray(observed)
        if start < 0 or y.ndim != 1 or y.shape != mask.shape or mask.dtype != bool:
            raise ValueError("Expected a nonnegative start and aligned label and boolean vectors")
        new = np.where(mask & np.isin(y, (0, 1, 2)), y, -1).astype(np.int8)
        old = state[start : start + len(y)]
        old[:] = np.where((old == -2) | (old == new), new, -1)
    edges = np.flatnonzero(np.r_[True, state[1:] != state[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        if 0 < a < b < size and state[a] > 0 and state[a - 1] >= 0 and state[b] >= 0:
            lengths[int(state[a]) - 1].append(int(b - a))
    return lengths


def estimate(lengths, d=3.0):
    """Estimate one kernel from complete run lengths pooled over labeled records."""
    if not math.isfinite(d) or d <= 0:
        raise ValueError("The quantile divisor d must be positive and finite")
    n = len(lengths)
    q10 = float(np.quantile(lengths, 0.10, method="linear")) if n else None
    candidate = min(40.0, max(12.0, q10 / d)) if n else 20.0
    width = math.floor(20.0 + min(n / 30.0, 1.0) * (candidate - 20.0) + 0.5)
    return dict(events=n, q10_samples=q10, width=width)


def _residual(p, observed, width):
    """Normalize the mass removed by opening over complete observed neighborhoods."""
    span = 2 * width - 1
    if p.size(-1) < span:
        return p.sum((0, 2)) * 0.0
    ok = F.max_pool1d((~observed).float(), span, 1) == 0
    eroded = -F.max_pool1d(-p, width, 1)
    opened = F.max_pool1d(eroded, width, 1)
    center = p[:, :, width - 1 : 1 - width]
    mass = (center.detach() * ok).sum((0, 2))
    denominator = torch.maximum(mass, 0.01 * ok.sum()).clamp_min(1.0)
    return (F.relu(center - opened - 1e-6) * ok).sum((0, 2)) / denominator


def duration(logits, observed, widths=(20, 20)):
    """Unweighted batch loss for [B,3,T] logits and a [B,1,T] boolean mask.

    Widths are in samples, acceleration first. The default is the fixed 5 s control.
    """
    if (
        logits.ndim != 3
        or logits.size(1) != 3
        or observed.shape != logits[:, :1].shape
        or observed.dtype != torch.bool
        or len(widths) != 2
        or any(type(k) is not int or k < 2 for k in widths)
    ):
        raise ValueError(
            "Expected [B,3,T] logits, [B,1,T] boolean mask and two integer widths >= 2"
        )
    p = torch.where(observed, logits.float(), 0.0).softmax(1)[:, 1:]
    if widths[0] == widths[1]:
        return _residual(p, observed, widths[0]).mean()
    return torch.cat([_residual(p[:, i : i + 1], observed, k) for i, k in enumerate(widths)]).mean()


def continuation_loss(supervised, semi, reg_l, reg_u, step, w=0.05):
    """Combine base losses and the two duration() outputs at a one-based update.

    reg_l uses labeled student logits and reg_u uses perturbed unlabeled student
    logits. Both calls use the same class widths. The supervised warm-up omits them.
    """
    if step < 1 or not math.isfinite(w) or w < 0:
        raise ValueError("Expected a positive step and a finite nonnegative weight")
    ramp = supervised.new_tensor(min(step / 50.0, 1.0), dtype=torch.float32)
    return supervised + ramp * semi + w * reg_l + w * ramp * reg_u
