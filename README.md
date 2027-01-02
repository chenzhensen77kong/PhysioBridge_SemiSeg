# PhysioBridge-SemiSeg

PyTorch implementation of *Duration regularization for semi-supervised fetal heart rate event segmentation with baseline anchoring*.

PhysioBridge-SemiSeg estimates the baseline and marks accelerations and decelerations in a single fetal heart rate (FHR) trace. A teacher model supplies pseudo-labels for overlapping unlabeled windows. A duration loss penalizes brief peaks in event probability during training, so inference needs no minimum event length.

**中文简介**　PhysioBridge-SemiSeg 从单通道胎心率信号中估计基线，并标出加速和减速的起止位置。模型利用重叠的无标注窗口进行半监督学习，在训练时抑制短暂的概率尖峰，推理时不按时长删除事件。

## Quick start

Run from the repository root with Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python demo.py
```

The CPU demo generates synthetic 4 Hz signals, runs one supervised update and one semi-supervised update, then merges predictions from two 20-minute windows. A successful run prints `Synthetic example passed.` This checks the code path only.

## Working with your own data

Each 20-minute window contains **4,800 samples at 4 Hz** in beats per minute. At each sample, the model predicts a baseline and probabilities for background, acceleration and deceleration.

| Task | Implementation |
| --- | --- |
| Estimate the baseline and segment events | [Wavelet–Transformer backbone](physiobridge/model.py) and [prediction heads](physiobridge/heads.py) |
| Train on labeled and unlabeled windows | [Teacher–student training](physiobridge/train.py) and [duration regularization](physiobridge/duration.py) |
| Merge windows and score events | [Offline inference](physiobridge/predict.py) and [event macro F1](physiobridge/metrics.py) |

See the [training and inference guide](USAGE.md) for the data format, commands and evaluation protocol.

**Research use only.** This repository contains no clinical recordings, annotations or pretrained weights.
