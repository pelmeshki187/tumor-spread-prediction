"""Sample hard background patches during segmentation training."""
import numpy as np
import torch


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
