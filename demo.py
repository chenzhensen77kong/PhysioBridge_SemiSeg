"""Exercise the complete training and inference path using only synthetic signals."""

import argparse
from pathlib import Path

import numpy as np
import torch

from physiobridge.data import WINDOW, prepare
from physiobridge.duration import duration
from physiobridge.model import load_student
from physiobridge.predict import predict, record
from physiobridge.train import fit


def trace(seed):
    """Simulate one 25-minute signal with excursions and a short dropout."""
    rng = np.random.default_rng(seed)
    t = np.arange(6000) / 4
    baseline = 139 + rng.uniform(-4, 4) + 3 * np.sin(t / 160)
    bpm = baseline + 1.8 * np.sin(t / 3) + rng.normal(0, 0.7, len(t))
    labels = np.zeros(len(t), dtype=np.int8)
    for center, width, height in [(240, 24, 24), (515, 34, -32), (904, 27, 26), (1205, 48, -27)]:
        d = (t - center - rng.uniform(-10, 10)) / width
        inside = np.abs(d) < 1
        bpm[inside] += height * np.cos(np.pi * d[inside] / 2) ** 2
        labels[inside] = 1 if height > 0 else 2
    bpm[2960:3000] = np.nan
    return bpm.astype(np.float32), labels, baseline.astype(np.float32)


def windows(x):
    return np.stack([x[:WINDOW], x[-WINDOW:]])


def example_data():
    bpm, events, baseline = trace(1)
    unlabeled, _, _ = trace(2)
    starts = np.array([0, 1200])
    return dict(
        l_bpm=windows(bpm),
        l_events=windows(events),
        l_baseline=windows(baseline),
        l_start=starts,
        l_record=np.array([0, 0]),
        u_bpm=windows(unlabeled),
        u_start=starts,
        u_record=np.array([1, 1]),
        u_source=np.array([0, 0]),
    )


def show_duration():
    # Equal peak heights, different lengths, fixed 20-sample opening.
    penalties = []
    for width in (8, 40):
        logits = torch.zeros(1, 3, 160)
        logits[:, 0] = 6
        logits[:, 1, 60 : 60 + width] = 12
        penalties.append(duration(logits, torch.ones(1, 1, 160, dtype=torch.bool)).item())
    print(
        f"Duration penalty on synthetic peaks   2 s = {penalties[0]:.4f}   10 s = {penalties[1]:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="Write synthetic input files to a new directory"
    )
    parser.add_argument(
        "--weights", type=Path, help="Use a trained student instead of two demo updates"
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    train = example_data()
    test_bpm, _, _ = trace(3)
    valid = np.isfinite(test_bpm)
    x = windows(test_bpm)
    starts = np.array([0, 1200])
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.export / "train.npz", **train)
        np.save(args.export / "bpm.npy", x)
        np.save(args.export / "starts.npy", starts)
        print(f"Saved synthetic inputs to {args.export}")

    show_duration()
    if args.weights:
        net = load_student(args.weights)
    else:
        net = fit(prepare(train), warm_steps=1, semi_steps=1, batch_size=2, pair_batch=1)
    out = predict(net, torch.from_numpy(x))
    probs = out["event_probabilities"].numpy()
    merged = record(probs, starts, len(test_bpm), valid)
    np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(merged["record_raw"] == -1, ~valid)
    if not torch.isfinite(out["baseline_bpm"]).all():
        raise RuntimeError("Nonfinite baseline")
    print("Window probabilities", probs.shape, " |  Merged labels", merged["record_raw"].shape)
    print("Synthetic example passed. This checks the pipeline only.")


if __name__ == "__main__":
    main()
