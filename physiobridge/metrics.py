"""Unfiltered recording-level event scores for accelerations and decelerations."""

import numpy as np


def _runs(active):
    """Return disjoint half-open intervals, including runs at either edge."""
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    return edges.reshape(-1, 2).tolist()


def _matches(reference, prediction):
    # Both lists are ordered. Advance the interval that ends first.
    candidates = []
    i = j = 0
    while i < len(reference) and j < len(prediction):
        a, b = reference[i]
        c, d = prediction[j]
        overlap = min(b, d) - max(a, c)
        union = max(b, d) - min(a, c)
        if 2 * overlap >= union:
            candidates.append((-overlap / union, i, j))
        i += b <= d
        j += d <= b

    # Highest IoU first, then earlier reference and prediction.
    used_ref, used_pred = set(), set()
    for _, i, j in sorted(candidates):
        if i not in used_ref and j not in used_pred:
            used_ref.add(i)
            used_pred.add(j)
    return len(used_ref)


def event_counts(reference, prediction, valid=None):
    """Count one-to-one event matches at IoU >= 0.50 in a single recording.

    Pass aligned 1D labels (0 background, 1 acceleration, 2 deceleration).
    The optional binary scoring mask breaks runs at excluded samples. This
    mask may differ from the model's observation mask. All durations count.
    Rows are accelerations and decelerations. Columns are TP, FP and FN.
    """
    ref, pred = np.asarray(reference), np.asarray(prediction)
    if ref.ndim != 1 or pred.shape != ref.shape:
        raise ValueError("Expected aligned 1D reference and prediction arrays")
    mask = np.ones(ref.shape, dtype=bool) if valid is None else np.asarray(valid)
    if mask.shape != ref.shape or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected an aligned binary scoring mask")
    mask = mask.astype(bool, copy=False)
    if any(not np.isin(x[mask], [0, 1, 2]).all() for x in (ref, pred)):
        raise ValueError("Labels at scored samples must be 0, 1 or 2")

    counts = np.zeros((2, 3), dtype=np.int64)
    for label in (1, 2):
        targets = _runs(mask & (ref == label))
        guesses = _runs(mask & (pred == label))
        tp = _matches(targets, guesses)
        counts[label - 1] = tp, len(guesses) - tp, len(targets) - tp
    return counts


def macro_f1(counts):
    """Return mean event F1 across the two classes for one model.

    Sum event_counts over recordings before calling. The result is NaN if
    either class has neither reference nor predicted events in the pool.
    """
    values = np.asarray(counts)
    if (
        values.shape != (2, 3)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError("Expected two rows of nonnegative TP, FP and FN counts")
    tp, fp, fn = values.astype(np.float64).T
    denominator = 2 * tp + fp + fn
    if (denominator == 0).any():
        return float("nan")
    return float(np.mean(2 * tp / denominator))
