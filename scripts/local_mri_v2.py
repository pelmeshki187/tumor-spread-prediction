"""Local two-phase pilot. Keep checkpoints and validation arrays private."""
import argparse
import os
import time

import numpy as np
import torch

from ispy_trial import setup, patch, evaluate
from project_data import DATA, save_json


def sample(case, rng, shape):
    image, mask, points = case
    center = points[rng.integers(len(points))]
    positive = patch(image, mask, shape, center + rng.integers(-shape//4, shape//4))
    for _ in range(200):
        negative = patch(image, mask, shape, rng.integers(mask.shape[1:]))
        if not negative[1].any() and negative[0].std() > .01:
            return positive, negative
    raise ValueError("No nonempty background")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=["mama", "ispy"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    trial = DATA / "runs" / (args.cohort + "_technical")
    out = trial / "dynamic64"
    out.mkdir(exist_ok=True, parents=True)
    number = 903 if args.cohort == "mama" else 902
    name = f"Dataset{number}_BreastDCE"
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[key] = str(trial / key)
    os.environ["nnUNet_compile"] = "false"
    setup(args.cohort, trial, name, number)
    from nnunetv2.run.run_training import get_trainer_from_args
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    trainer = get_trainer_from_args(name, "3d_fullres", 0, plans_identifier="nnUNetResEncUNetMPlans")
    trainer.initialize()
    train, val = trainer.do_split()
    assert len(train) == 8 and len(val) == 2 and not set(train) & set(val)
    dataset = trainer.dataset_class(trainer.preprocessed_dataset_folder, train)
    shape = np.full(3, 64)
    assert not (shape % np.prod(trainer.configuration_manager.pool_op_kernel_sizes, axis=0)).any()
    cases = []
    for key in train:
        image, mask, *_ = dataset.load_case(key)
        mask = np.array(mask[:1])
        # Blosc2 decompresses just the requested region for each patch.
        cases.append((image, mask, np.argwhere(mask[0] == 1)))
    scales = trainer._get_deep_supervision_scales()
    losses = []
    path = out / "latest.pt"
    if args.resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["split"] == list(train) + list(val)
        trainer.network.load_state_dict(state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.grad_scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["rng"]
        losses, order = state["losses"], state["order"]
        del state
    elif path.exists():
        raise FileExistsError("Use --resume")
    if args.steps < max(1, len(losses)):
        parser.error("Invalid step count")
    start = time.monotonic()
    for i in range(len(losses), args.steps):
        if i % 8 == 0:
            order = rng.permutation(8).tolist()
        pairs = sample(cases[order[i % 8]], rng, shape)
        x, y = [torch.from_numpy(np.stack(a)).float() for a in zip(*pairs)]
        if not y[0].any() or not x.isfinite().all():
            raise ValueError("Invalid patch")
        labels = [torch.nn.functional.interpolate(y, scale_factor=tuple(s)).long() for s in scales]
        loss = trainer.train_step({"data": x, "target": labels})["loss"].item()
        if not np.isfinite(loss):
            raise FloatingPointError("Invalid loss")
        losses.append(loss)
        if len(losses) % 50 == 0 or i == 0:
            print(len(losses), np.mean(losses[-50:]), round(time.monotonic()-start, 1),
                  round(torch.cuda.max_memory_allocated()/2**20))
        if len(losses) % 250 == 0 or len(losses) == args.steps:
            torch.save(dict(model=trainer.network.state_dict(), optimizer=trainer.optimizer.state_dict(),
                            scaler=trainer.grad_scaler.state_dict(), rng=rng.bit_generator.state,
                            losses=losses, order=order, split=list(train)+list(val)), out / "tmp.pt")
            (out / "tmp.pt").replace(path)

    def save_case(index, prob, ref):
        np.savez(out / f"{args.steps}_{index}.npz", prob=prob, ref=ref)

    metrics = evaluate(trainer, val, shape, on_case=save_case)
    print(metrics)
    save_json(out / f"{args.steps}.json", dict(validation=metrics, losses=losses,
              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    main()
