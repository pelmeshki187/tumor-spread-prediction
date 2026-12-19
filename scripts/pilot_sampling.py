"""Patch sampling and paired DCE transforms for training and pilot experiments."""
import numpy as np
import torch
import torch.nn.functional as F


def patch(image, mask, shape, center):
    start = np.maximum(0, np.minimum(center-shape//2, np.array(mask.shape[1:])-shape))
    slices = (slice(None),) + tuple(slice(a, a+b) for a,b in zip(start, shape))
    y = mask[slices]
    pad = [(0, 0)] + [(0, int(a-b)) for a,b in zip(shape, y.shape[1:])]
    return np.pad(np.array(image[slices]), pad), np.pad(y == 1, pad)


def backgrounds(case, shape, rng, first, count=4):
    image, mask, _ = case
    pool = [first]
    for _ in range(32):
        if len(pool) == count:
            break
        candidate = patch(image, mask, shape, rng.integers(mask.shape[1:]))
        if not candidate[1].any() and candidate[0].std(dtype=np.float32) > .01:
            pool.append(candidate)
    return pool


@torch.no_grad()
def hardest(trainer, pool):
    if any(y.any() for _, y in pool):
        raise ValueError("Positive patch in background pool")
    net = trainer.network
    training = net.training
    scores = []
    try:
        net.eval()
        with torch.autocast("cuda", enabled=trainer.device.type == "cuda"):
            for batch in torch.from_numpy(np.stack([x for x, _ in pool])).float().split(2):
                logits = net(batch.to(trainer.device))
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                prob = logits.float().softmax(1)[:, 1].flatten(1)
                scores.append(prob.topk(min(256, prob.size(1)), dim=1).values.mean(1))
    finally:
        net.train(training)
    return pool[torch.cat(scores).argmax().item()]


def select(pilot, trainer, case, pairs, shape, step):
    if pilot.args.mode in ("full", "smoke", "refine"):
        start = 1500 if pilot.args.mode == "refine" else 1000
        progress = (step - start) / (pilot.args.steps - start)
        for group in trainer.optimizer.param_groups:
            group["lr"] = pilot.lr * (1 - progress)**.9
    # Keep one random background per five updates, independent of patient order.
    if step % 5 == 0:
        return pairs
    pool = backgrounds(case, shape, pilot.extra, pairs[1])
    return pairs[0], hardest(trainer, pool)


def augment(x, y, rng):
    # Both phases and the target share spatial transforms. Avoid mixing thick slices.
    axis = int(rng.integers(2, 5))
    x, y = x.flip(axis), y.flip(axis)
    scale = float(rng.uniform(.9, 1.1))
    grid = F.affine_grid((torch.eye(3, 4) * scale).expand(len(x), -1, -1), x.shape,
                         align_corners=False)
    target = F.grid_sample(y, grid, mode="nearest", align_corners=False)
    if target[0].any():
        x = F.grid_sample(x, grid, align_corners=False)
        y = target
    gain = float(rng.uniform(.9, 1.1))
    noise = rng.normal(0, .025, size=x.shape).astype(np.float32)
    return x * gain + torch.from_numpy(noise), y


class TverskyCE(torch.nn.Module):
    """Batch foreground Tversky with extra weight on false positives."""
    def forward(self, logits, target):
        logits = logits.float()
        p = logits.softmax(1)[:, 1]
        y = target[:, 0].long()
        tp = (p * y).sum()
        fp = (p * (1 - y)).sum()
        fn = ((1 - p) * y).sum()
        score = (tp + 1e-5) / (tp + .7 * fp + .3 * fn + 1e-5)
        return .6 * (1 - score) + .4 * F.cross_entropy(logits, y)
