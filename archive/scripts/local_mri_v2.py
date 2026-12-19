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
    run(args)


def run(args, pilot=None):
    trial = DATA / "runs" / (args.cohort + "_technical")
    out = trial / "dynamic64" if pilot is None else pilot.out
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
    shape = np.full(3, 64 if pilot is None else pilot.size)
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
    if args.resume or pilot is not None:
        source = path if pilot is None else pilot.source
        state = torch.load(source, map_location="cpu", weights_only=True)
        if pilot is not None:
            pilot.restore(state, trainer)
        if pilot is not None and pilot.expanded:
            extra = pilot.extend(trainer, cases)
            if not args.resume and args.mode == "expand":
                if state["split"] != list(train) + list(val):
                    raise ValueError("V2 split mismatch")
            elif state["split"] != list(train) + extra + list(val):
                raise ValueError("Expanded split mismatch")
            train = list(train) + extra
        elif state["split"] != list(train) + list(val):
            raise ValueError("Checkpoint split differs from training split")
        trainer.network.load_state_dict(state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.grad_scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["rng"]
        losses, order = state["losses"], state["order"]
        del state
    elif path.exists():
        raise FileExistsError("Use --resume")
    if args.steps < max(1, len(losses)):
        raise ValueError("Invalid step count")
    if pilot is not None and args.probe:
        pilot.probe(trainer, val, shape)
        return
    start = time.monotonic()
    for i in range(len(losses), args.steps):
        offset = (i - 1000) % len(cases)
        if offset == 0:
            order = rng.permutation(len(cases)).tolist()
        case = cases[order[offset]]
        pairs = sample(case, rng, shape)
        if pilot is not None:
            pairs = pilot.select(trainer, case, pairs, shape, i)
        x, y = [torch.from_numpy(np.stack(a)).float() for a in zip(*pairs)]
        if pilot is not None:
            x, y = pilot.transform(x, y)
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
        if pilot is not None:
            if len(losses) % 500 == 0 or len(losses) == args.steps:
                pilot.validate(trainer, val, shape, losses, rng, order, train)
        elif len(losses) % 250 == 0 or len(losses) == args.steps:
            torch.save(dict(model=trainer.network.state_dict(), optimizer=trainer.optimizer.state_dict(),
                            scaler=trainer.grad_scaler.state_dict(), rng=rng.bit_generator.state,
                            losses=losses, order=order, split=list(train)+list(val)), out / "tmp.pt")
            (out / "tmp.pt").replace(path)

    if pilot is not None:
        return

    def save_case(index, prob, ref):
        np.savez(out / f"{args.steps}_{index}.npz", prob=prob, ref=ref)

    metrics = evaluate(trainer, val, shape, on_case=save_case)
    print(metrics)
    save_json(out / f"{args.steps}.json", dict(validation=metrics, losses=losses,
              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    main()
