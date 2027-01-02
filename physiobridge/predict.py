"""Paper model inference. Requires only PyTorch and NumPy. Inputs are offline 4 Hz windows."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .model import load_student


def rows(path):
    x = np.load(path, allow_pickle=False)
    if not isinstance(x, np.ndarray):
        raise ValueError("Expected an array saved with numpy.save")
    if x.ndim == 1:
        x = x[None]
    if x.ndim == 3 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 2 or not len(x) or x.shape[1] != 4800 or x.dtype.kind not in "biuf":
        raise ValueError("Expected a numeric [4800], [B,4800] or [B,1,4800] .npy array at 4 Hz")
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


@torch.inference_mode()
def predict(net, bpm, mask=None):
    if net.training or bpm.ndim != 2 or bpm.shape[1] != 4800 or len(bpm) < 1:
        raise ValueError("Expected loaded network and 4,800-point input rows")
    if mask is not None and (mask.shape != bpm.shape or not torch.all((mask == 0) | (mask == 1))):
        raise ValueError("Invalid observation mask")
    return net.predict_bpm(bpm, mask)


def record(p, starts, length, valid):
    """Raw class labels, averaged class probabilities, and overlap multiplicity."""
    starts = np.asarray(starts)
    p = np.asarray(p)
    m = np.asarray(valid)
    if (
        m.shape != (length,)
        or not np.isin(m, [0, 1]).all()
        or starts.ndim != 1
        or not starts.size
        or p.shape != (starts.size, 3, 4800)
        or starts.dtype.kind not in "iu"
        or (starts < 0).any()
        or (starts > length - 4800).any()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1.0, atol=1e-5)
    ):
        raise ValueError("Invalid timeline, mask, offsets or probabilities")
    accum = np.zeros((3, length), np.float64)
    count = np.zeros(length, np.int32)
    for off, x in zip(starts, p, strict=True):
        sl = slice(int(off), int(off) + 4800)
        accum[:, sl] += x
        count[sl] += 1
    ok = (count > 0) & m.astype(bool)
    raw = accum.argmax(0).astype(np.int8)
    raw[~ok] = -1
    prob = accum / np.maximum(count, 1)
    prob[:, ~ok] = 0.0
    return dict(record_raw=raw, record_probabilities=prob.astype(np.float32), overlap_count=count)


def main(args):
    torch.set_num_threads(3)
    net = load_student(args.weights, args.device)
    bpm = rows(args.bpm)
    mask = rows(args.mask) if args.mask else None
    if mask is not None and mask.shape != bpm.shape:
        raise ValueError("Window masks must match bpm rows")
    if args.out.suffix != ".npz" or args.out.exists():
        raise ValueError("Use a new .npz filename")
    parts = {}
    for i in range(0, len(bpm), 16):
        sl = slice(i, i + 16)
        chunk = predict(
            net, bpm[sl].to(args.device), mask[sl].to(args.device) if mask is not None else None
        )
        for k, t in chunk.items():
            parts.setdefault(k, []).append(t.cpu().numpy())
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if args.starts:
        starts = np.load(args.starts, allow_pickle=False)
        if (
            not isinstance(starts, np.ndarray)
            or starts.shape != (len(bpm),)
            or starts.dtype.kind not in "iu"
            or (starts < 0).any()
        ):
            raise ValueError("Use sample offsets for a single recording")
        starts = starts.astype(np.int64)
        if (starts < 0).any():
            raise ValueError("Sample offsets exceed the signed integer range")
        n = int(starts.max()) + 4800
        valid = np.load(args.valid, allow_pickle=False) if args.valid else None
        if valid is None:
            valid = np.zeros(n, dtype=bool)
            for off, flag in zip(starts, out["valid_mask"][:, 0], strict=True):
                valid[int(off) : int(off) + 4800] |= flag
        out.update(record(out["event_probabilities"], starts, n, valid))
    elif args.valid:
        raise ValueError("Record mask requires window starts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as fh:
        np.savez_compressed(fh, **out)
    print("Saved", len(bpm), "windows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True, help="Full student checkpoint (.pt)")
    p.add_argument(
        "--bpm", type=Path, required=True, help="FHR in bpm, 4,800 samples per row (.npy)"
    )
    p.add_argument("--out", type=Path, required=True, help="New predictions file (.npz)")
    p.add_argument("--mask", type=Path, help="Binary window masks (.npy)")
    p.add_argument(
        "--starts", type=Path, help="Start samples of windows from a single recording (.npy)"
    )
    p.add_argument("--valid", type=Path, help="Recording-level scoring mask with --starts (.npy)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    main(p.parse_args())
