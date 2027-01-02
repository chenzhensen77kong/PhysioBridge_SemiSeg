"""Convert 4 Hz windows to training tensors. Only labeled records supply targets."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .duration import complete_lengths, estimate
from .losses import sdm_targets
from .model import fill_missing

WINDOW = 4800


@dataclass
class TrainingSet:
    labeled: dict[str, torch.Tensor]
    unlabeled: dict[str, torch.Tensor]
    pairs: torch.Tensor
    sources: list[int]
    weights: torch.Tensor
    widths: tuple[int, int]


def concepts(fhr, mask):
    """Five single-channel signal descriptors computed from the filled window."""
    p = np.pad(fhr, (300, 300), mode="edge")
    c = np.concatenate(([0.0], np.cumsum(p, dtype=np.float64)))
    base = (c[601:] - c[:-601]) / 601
    residual = (fhr - base) * mask
    return np.array(
        [
            (np.median(base) - 140) / 20,
            np.abs(np.diff(fhr)).mean() / 5,
            np.ptp(fhr.reshape(20, 240), axis=1).mean() / 25,
            np.maximum(0, residual).mean() / 10,
            np.maximum(0, -residual).mean() / 10,
        ],
        np.float32,
    )


def raw_observed(raw):
    """Pre-interpolation reliability rule on a complete 4 Hz recording.

    Short runs bounded by dropouts are removed first. Then remove brief islands
    shifted in the same direction from both nearest retained neighbors.
    """
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError("Pass a one-dimensional raw recording")
    valid = np.isfinite(raw) & (raw >= 50) & (raw <= 220)
    starts = np.flatnonzero(~valid[:-1] & valid[1:]) + 1
    ends = np.flatnonzero(valid[:-1] & ~valid[1:]) + 1
    # Only examine runs with an actual preceding gap
    # and a subsequent dropout. A final run has no right delimiter.
    ends_for_starts = np.searchsorted(ends, starts, side="right")
    runs = [(int(a), int(ends[j])) for a, j in zip(starts, ends_for_starts) if j < len(ends)]
    for a, b in runs:
        if b - a < 20:
            valid[a:b] = False
    for a, b in runs:
        if 20 <= b - a < 120:
            left = np.flatnonzero(valid[:a])
            right = np.flatnonzero(valid[b:])
            if left.size and right.size:
                first_jump = raw[a] - raw[left[-1]]
                last_jump = raw[b - 1] - raw[b + right[0]]
                if (first_jump < -25 and last_jump < -25) or (first_jump > 25 and last_jump > 25):
                    valid[a:b] = False
    return valid


def _array(data, name, shape, integer=False):
    if name not in data:
        raise ValueError(f"Missing training field {name}")
    a = np.asarray(data[name])
    if a.shape != shape or a.dtype.kind not in ("iu" if integer else "biuf"):
        raise ValueError(f"Check the shape and dtype of {name}, expected {shape}")
    if integer:
        a = a.astype(np.int64, copy=False)
        if (a < 0).any():
            raise ValueError(f"Use nonnegative integer indices for {name}")
    return a


def _windows(data, prefix):
    bpm = np.asarray(data[prefix + "_bpm"], dtype=np.float32)
    if bpm.ndim != 2 or bpm.shape[1] != WINDOW or not len(bpm):
        raise ValueError(f"Expected {prefix}_bpm to contain rows of {WINDOW} samples")
    n = len(bpm)
    records = _array(data, prefix + "_record", (n,), integer=True)
    starts = _array(data, prefix + "_start", (n,), integer=True)
    if len(set(zip(records, starts))) != n:
        raise ValueError("Each recording and window start must be unique within a split")
    observed = np.isfinite(bpm) & (bpm >= 50) & (bpm <= 220)
    if prefix + "_mask" in data:
        mask = _array(data, prefix + "_mask", bpm.shape)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("Expected binary observation masks")
        observed &= mask.astype(bool)
    m = torch.from_numpy(observed[:, None])
    x = torch.from_numpy(np.where(observed, (bpm - 140.0) / 20.0, 0.0)[:, None])
    descriptors = []
    for part, valid in zip(x.split(128), m.split(128), strict=True):
        clean, ok = fill_missing(part, valid)
        descriptors.extend(
            concepts(v[0] * 20 + 140, q[0]) for v, q in zip(clean.numpy(), ok.numpy(), strict=True)
        )
    return dict(x=x, m=m, concept=torch.from_numpy(np.stack(descriptors))), records, starts


def _pairs(data, records, starts):
    """Use explicit eligible pairs if available, otherwise adjacent overlapping windows."""
    n = len(records)
    source = (
        _array(data, "u_source", (n,), integer=True)
        if "u_source" in data
        else np.zeros(n, dtype=np.int64)
    )
    if len(set(zip(records, source))) != len(set(records)):
        raise ValueError("Each recording must have a single source")
    if "u_pairs" in data:
        pairs = np.asarray(data["u_pairs"])
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or pairs.dtype.kind not in "iu"
            or (pairs < 0).any()
            or (pairs >= n).any()
        ):
            raise ValueError("u_pairs must have two columns of valid row indices")
        a, b = pairs.astype(np.int64).T
    else:
        order = np.lexsort((starts, records))
        a, b = order[:-1], order[1:]
        keep = (records[a] == records[b]) & (starts[b] - starts[a] < WINDOW)
        a, b = a[keep], b[keep]
    delta = starts[b] - starts[a]
    if (
        not len(a)
        or len(set(zip(a, b))) != len(a)
        or (records[a] != records[b]).any()
        or (delta <= 0).any()
        or (delta >= WINDOW).any()
    ):
        raise ValueError(
            "Supply distinct, time-ordered overlapping pairs within unlabeled recordings"
        )
    return torch.from_numpy(np.column_stack([a, b, delta])), source[a].tolist()


def prepare(data):
    """Accept a dict of arrays or an open training NPZ. Keep training tensors on CPU."""
    lb, lr, ls = _windows(data, "l")
    u, ur, us = _windows(data, "u")
    if np.intersect1d(lr, ur).size:
        raise ValueError("Labeled and unlabeled records must be disjoint")
    pairs, sources = _pairs(data, ur, us)
    # A wrong start index would train the student to agree at unrelated times.
    signals, masks = u["x"][:, 0].numpy(), u["m"][:, 0].numpy()
    for a, b, offset in pairs.tolist():
        shared = masks[a, offset:] & masks[b, :-offset]
        if np.any(shared & (signals[a, offset:] != signals[b, :-offset])):
            raise ValueError(f"Misaligned FHR in unlabeled windows {a} and {b}. Check u_start.")
    observed = lb["m"][:, 0].numpy()
    labels = _array(data, "l_events", observed.shape)
    if not np.isin(labels[observed], [0, 1, 2]).all():
        raise ValueError("Observed training events must be 0, 1 or 2")
    labels = np.where(observed, labels, 0).astype(np.int64)
    counts = np.bincount(labels[observed], minlength=3)
    if counts.min() == 0:
        raise ValueError("The labeled pool must include all three classes")
    weights = torch.sqrt(counts[0].item() / torch.from_numpy(counts))
    base = _array(data, "l_baseline", observed.shape).astype(np.float32)
    bv = observed & np.isfinite(base) & (base >= 50) & (base <= 220)
    if not bv.any():
        raise ValueError("Provide baseline references in bpm on observed samples")
    by_record = defaultdict(list)
    sdms, masks = [], []
    for r, s, y, m in zip(lr, ls, labels, observed, strict=True):
        by_record[int(r)].append((int(s), y, m))
        target, keep = sdm_targets(y, m)
        sdms.append(target)
        masks.append(keep)
    totals = ([], [])
    for windows in by_record.values():
        # The first stored window may begin well after the recording starts.
        origin = min(s for s, _, _ in windows)
        lengths = complete_lengths((s - origin, y, m) for s, y, m in windows)
        for total, runs in zip(totals, lengths, strict=True):
            total.extend(runs)
    widths = tuple(estimate(lengths)["width"] for lengths in totals)
    lb.update(
        y=torch.from_numpy(labels),
        bv=torch.from_numpy(bv[:, None]),
        base=torch.from_numpy(np.where(bv, (base - 140) / 20, 0.0)[:, None]),
        sd=torch.from_numpy(np.stack(sdms)),
        sm=torch.from_numpy(np.stack(masks)),
    )
    return TrainingSet(lb, u, pairs, sources, weights, widths)
