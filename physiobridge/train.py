"""Train PhysioBridge-SemiSeg with supervised warm-up and EMA teacher guidance."""

import argparse
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .data import prepare
from .duration import continuation_loss, duration
from .losses import SustainedPhysiologicalClosedLoopLoss, supervised, unsupervised
from .model import FORMAT, MODEL, PhysioBridgeNet


def schedule(size, steps, batch, seed):
    rng = torch.Generator().manual_seed(seed)
    order = torch.cat(
        [torch.randperm(size, generator=rng) for _ in range(math.ceil(steps * batch / size))]
    )
    return order[: steps * batch].reshape(steps, batch)


def shift_levels(batch, max_bpm, generator):
    """Apply one constant L-only offset to FHR, reference and level descriptor together.

    Bound the shift, never clip individual points. Event timing and SDM stay unchanged.
    """
    if not max_bpm:
        return batch
    x, valid = batch["x"], batch["m"]
    base, bv = batch["base"], batch["bv"]
    shift = (torch.rand((x.size(0), 1, 1), device=x.device, generator=generator) * 2 - 1) * (
        max_bpm / 20.0
    )
    lo = torch.minimum(
        x.masked_fill(~valid, torch.inf).amin(-1, True),
        base.masked_fill(~bv, torch.inf).amin(-1, True),
    )
    hi = torch.maximum(
        x.masked_fill(~valid, -torch.inf).amax(-1, True),
        base.masked_fill(~bv, -torch.inf).amax(-1, True),
    )
    shift = shift.clamp(min=(-4.5 - lo).clamp_max(0.0), max=(4.0 - hi).clamp_min(0.0))
    shift = torch.where(valid.any(-1, True), shift, 0.0)
    desc = batch["concept"].clone()
    desc[:, 0] += shift[:, 0, 0]
    return {
        **batch,
        "x": torch.where(valid, x + shift, x),
        "base": torch.where(bv, base + shift, base),
        "concept": desc,
    }


@torch.no_grad()
def ema_update(teacher, student):
    for t, s in zip(teacher.parameters(), student.parameters(), strict=True):
        t.lerp_(s, 0.01)
    for t, s in zip(teacher.buffers(), student.buffers(), strict=True):
        t.copy_(s)


def balanced_order(sources, steps, batch, seed):
    """Draw pairs in rotation by source. Reshuffle after exhausting all pairs."""
    if not sources:
        raise ValueError("At least one unlabeled pair is required")
    rng = torch.Generator().manual_seed(seed)
    buckets = defaultdict(list)
    for i, source in enumerate(sources):
        buckets[source].append(i)

    def shuffle(values):
        return [values[j] for j in torch.randperm(len(values), generator=rng).tolist()]

    selected = []
    total = steps * batch
    while len(selected) < total:
        queues = [shuffle(buckets[c]) for c in shuffle(sorted(buckets))]
        while queues and len(selected) < total:
            for queue in queues:
                selected.append(queue.pop())
                if len(selected) == total:
                    break
            queues = [queue for queue in queues if queue]
    batches = [shuffle(selected[i : i + batch]) for i in range(0, total, batch)]
    return torch.tensor(shuffle(batches), dtype=torch.long)


def _batch(pool, ids, device):
    return {k: v[ids].to(device) for k, v in pool.items()}


def fit(
    data, *, seed=315159, warm_steps=400, semi_steps=200, batch_size=16, pair_batch=8, device="cpu"
):
    """Fit both phases. Return the final student, with no checkpoint selection."""
    if min(warm_steps, semi_steps, batch_size, pair_batch) < 1:
        raise ValueError("Both phases and their batches must be nonempty")
    torch.manual_seed(seed)
    model = PhysioBridgeNet(**MODEL).to(device).train()
    weights = data.weights.to(device)
    criterion = SustainedPhysiologicalClosedLoopLoss()
    noise = torch.Generator(device=device).manual_seed(seed + 4)
    picks = balanced_order(data.sources, semi_steps, pair_batch, seed + 3)
    print(f"Labeled windows = {len(data.labeled['x'])}   Unlabeled pairs = {len(data.pairs)}")
    print(f"Duration widths in samples (acceleration, deceleration) = {data.widths}")

    for phase, steps, lr in [("warm", warm_steps, 1e-3), ("semi", semi_steps, 5e-4)]:
        semi = phase == "semi"
        order = schedule(len(data.labeled["x"]), steps, batch_size, seed + (2 if semi else 1))
        level = torch.Generator(device=device).manual_seed(seed + (6 if semi else 5))
        if semi:
            teacher = deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=5e-5)
        for j in range(steps):
            torch.manual_seed(seed + (20000 if semi else 10000) + j)
            optimizer.zero_grad(set_to_none=True)
            a = shift_levels(_batch(data.labeled, order[j], device), 20.0, level)
            out = model(a["x"], a["m"])
            loss, _ = supervised(out, a, weights)
            if semi:
                left, right, offsets = data.pairs[picks[j]].unbind(1)
                b = _batch(data.unlabeled, torch.cat([left, right]), device)
                with torch.no_grad():
                    weak = teacher(b["x"], b["m"])["seg_logits"]
                strong = b["x"] + 0.05 * torch.randn(b["x"].shape, device=device, generator=noise)
                student = model(strong, b["m"])
                extra = unsupervised(student, weak, b, offsets.to(device), criterion)
                reg_l = duration(out["seg_logits"], a["m"], data.widths)
                reg_u = duration(student["seg_logits"], b["m"], data.widths)
                loss = continuation_loss(loss, extra, reg_l, reg_u, j + 1)
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Nonfinite {phase} loss at step {j + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            cosine.step()
            if semi:
                ema_update(teacher, model)
            if j == 0 or (j + 1) % 50 == 0 or j + 1 == steps:
                print(f"{phase} {j + 1}/{steps}  loss={loss.item():.5f}", flush=True)
    return model.eval()


def save_student(net, path, **metadata):
    """Save only the model, its configuration and training hyperparameters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(
            dict(
                format=FORMAT,
                model=MODEL,
                role="student",
                arm="Full",
                state=net.state_dict(),
                training=metadata,
            ),
            stream,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Training arrays (.npz)")
    p.add_argument("--out", type=Path, required=True, help="New checkpoint (.pt)")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=315159)
    p.add_argument("--warm-steps", type=int, default=400)
    p.add_argument("--semi-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16, help="Labeled windows per step")
    p.add_argument(
        "--pair-batch", type=int, default=8, help="Unlabeled pairs per semi-supervised step"
    )
    args = p.parse_args()
    if args.out.suffix != ".pt" or args.out.exists():
        p.error("Use a new .pt output path")
    torch.set_num_threads(3)
    with np.load(args.data, allow_pickle=False) as arrays:
        data = prepare(arrays)
    config = dict(
        seed=args.seed,
        warm_steps=args.warm_steps,
        semi_steps=args.semi_steps,
        batch_size=args.batch_size,
        pair_batch=args.pair_batch,
    )
    net = fit(data, device=args.device, **config)
    save_student(net, args.out, widths=data.widths, **config)
    print(f"Saved final student to {args.out}")


if __name__ == "__main__":
    main()
