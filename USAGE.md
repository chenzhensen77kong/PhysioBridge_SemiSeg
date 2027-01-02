# Training and inference

Run the commands below from the [repository root](README.md). The examples use CPU by default. Add `--device cuda` to the training or prediction command to use a CUDA-enabled PyTorch installation. The examples were tested with Python 3.12, PyTorch 2.12.1 and NumPy 2.3.5.

## Try the file-based workflow

The first command writes three synthetic input files into a new directory. The second saves a small test run, and the third reloads that student and merges predictions on a separate synthetic trace. Use fresh output paths for each run.

```bash
python demo.py --export runs/example
python -m physiobridge.train --data runs/example/train.npz --out runs/student.pt --warm-steps 2 --semi-steps 2 --batch-size 2 --pair-batch 1
python -m physiobridge.predict --weights runs/student.pt --bpm runs/example/bpm.npy --starts runs/example/starts.npy --out runs/predictions.npz
```

The two windows start 1,200 samples apart. The merged output spans 6,000 samples, including a 40-sample gap.

```python
import numpy as np

with np.load("runs/predictions.npz", allow_pickle=False) as out:
    print(out["baseline_bpm"].shape)         # (2, 1, 4800)
    print(out["event_probabilities"].shape)  # (2, 3, 4800)
    print(out["record_raw"].shape)           # (6000,)
```

## Training data

Prepare a NumPy `.npz` archive with numeric arrays. Each row is a 20-minute window sampled at 4 Hz. Use a consistent integer key for each recording across both subsets. Keep duplicate recordings in the same split and exclude validation and test recordings from training.

| Array | Shape | Meaning |
| --- | --- | --- |
| `l_bpm`, `u_bpm` | `[L, 4800]`, `[U, 4800]` | Labeled and unlabeled FHR in bpm |
| `l_events` | `[L, 4800]` | 0 background, 1 acceleration, 2 deceleration at observed samples |
| `l_baseline` | `[L, 4800]` | Reference baseline in bpm, with NaN for unavailable targets |
| `l_record`, `u_record` | `[L]`, `[U]` | Nonnegative recording keys, disjoint between sets |
| `l_start`, `u_start` | `[L]`, `[U]` | Zero-based integer start samples within each recording |
| `l_mask`, `u_mask` | Same as corresponding FHR | Optional binary masks, 1 for observed samples |
| `u_source` | `[U]` | Optional nonnegative integer source per window for balanced sampling |
| `u_pairs` | `[P, 2]` | Optional pairs of row indices in `u_bpm`, earlier window first |

The labeled pool must contain all three classes and valid baseline targets. Without `u_pairs`, the loader pairs consecutive overlapping windows within each unlabeled recording. At least one pair is required. FHR values must match wherever both windows of a pair have observed samples at the same recording time. See [example_data](demo.py) for a complete example.

### Observation masks

The loader accepts finite FHR values in the range 50–220 bpm and intersects them with any supplied observation mask. The model normalizes FHR as `(bpm - 140) / 20` and interpolates gaps within each window. Invalid points stay masked.

The study also screened each full raw recording before windowing. When both raw and processed signals are available, use [raw_observed](physiobridge/data.py) on the raw recording. For each window, intersect the corresponding slice of that mask with exact equality between the raw and processed values. Pass this result as the observation mask. The default range check alone cannot recover this information.

## Train a student on your recordings

Replace `data/train.npz` with the path to the archive you prepared above. To try the default schedule on synthetic data, use `runs/example/train.npz` from the first example.

```bash
python -m physiobridge.train --data data/train.npz --out runs/full.pt
```

The default Full model has 104,861 trainable parameters. Training uses 400 supervised steps followed by 200 semi-supervised steps. Each step uses 16 labeled windows. The second phase adds eight pairs of unlabeled windows per step, with a teacher updated by exponential moving average. The sampler cycles through sources and reuses pairs only after exhausting the pool.

Duration kernels are estimated from complete events in labeled training recordings. Overlapping windows count each complete event once. The trainer saves the final student. This portable implementation accepts user-prepared arrays. Reproducing the study scores requires the original data and partitions.

## Predict and score

Use the saved student with your own `data/bpm.npy` file, or substitute `runs/example/bpm.npy` for a synthetic input.

```bash
python -m physiobridge.predict --weights runs/full.pt --bpm data/bpm.npy --out runs/output.npz
```

- `--bpm` accepts a NumPy array of shape `[4800]`, `[B, 4800]` or `[B, 1, 4800]`. Supply the optional binary observation mask through `--mask mask.npy`.
- Per-window outputs are `baseline_bpm`, `event_probabilities`, `event_labels`, two signed distance maps in `sdm` and `valid_mask`. Labels are −1 for missing samples, 0 for background, 1 for acceleration and 2 for deceleration.
- For windows from **one recording**, add `--starts starts.npy` with a zero-based integer start sample for each window. The model averages aligned probabilities before assigning labels. The file also contains `record_raw`, `record_probabilities` and `overlap_count`.
- By default, merged labels require at least one observed window at that position. With `--starts`, an optional recording-level `--valid valid.npy` replaces that mask for scoring. Uncovered positions always receive −1.

Call [event_counts](physiobridge/metrics.py) separately for each recording. Pass one-dimensional reference and predicted labels plus a binary scoring mask that excludes unavailable labels. A gap in the mask breaks an event. Within each class, the scorer matches events one to one in descending order of intersection over union (IoU), accepting IoU ≥ 0.50. Sum counts over recordings before calling `macro_f1`. It returns NaN if either class has neither reference events nor predicted events in the entire pool.

## Tests

```bash
python -m unittest discover -s tests -v
```
