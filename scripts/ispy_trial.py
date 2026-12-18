"""Isolated ResEnc M trial on ten volumes per cohort. No reusable weights."""
import json
import os
import argparse

import numpy as np
import torch

from mri_io import digest
from nnunet_stage import stage
from prepare_mri import prepare
from project_data import DATA, save_json


def setup(cohort, trial, name, number):
    mama = cohort == "mama"
    source = DATA / ("raw/mama_sample/catalog.json" if mama else "raw/breastdcedl_ispy_sample/source.json")
    meta = json.loads(source.read_text())
    cases = list(meta) if mama else meta["cases"]
    if len(set(cases)) != 10 or len(cases) != 10:
        raise ValueError("Expected 10 separate patients")
    if mama:
        files = json.loads((source.parent / "files.json").read_text())
        for key in cases:
            if not key.startswith("NACT_") or not key[5:].isdigit():
                raise ValueError("Technical trial permits NACT only")
            for phase in ("pre", "post1", "mask"):
                filename = f"{key}_{phase}.nii.gz"
                if files[filename]["entity"] != meta[key][phase] or files[filename]["sha256"] != digest(source.parent / filename):
                    raise ValueError("MAMA-MIA file integrity mismatch")
    rows = []
    for i, key in enumerate(cases):
        prefix = f"{source.parent.name}/{key}_"
        rows.append({"patient_key": key, "study_uid": "index", "source_id": key,
                     "pre": prefix+("pre.nii.gz" if mama else "acq0.nii.gz"),
                     "post1": prefix+("post1.nii.gz" if mama else "acq1.nii.gz"),
                     "mask": prefix+"mask.nii.gz", "role": "train" if i < 8 else "val"})
    raw = trial / "nnUNet_raw" / name
    if not raw.exists():
        prepare(rows, raw, "development", {"split": "technical_only", "source": digest(source)})
    if json.loads((raw / "index.json").read_text())["sources"]["source"] != digest(source):
        raise ValueError("Different source in cached technical dataset")
    if not (trial / "nnUNet_preprocessed" / name / "verified_inputs.json").exists():
        stage("plan", number, processes=1)


@torch.inference_mode()
def evaluate(trainer, val, shape, post_only=False, on_case=None, plane_size=None, dataset=None):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    trainer.set_deep_supervision_enabled(False)
    trainer.network.eval()
    predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=False,
                                perform_everything_on_device=True, allow_tqdm=False)
    trainer.configuration_manager.configuration["patch_size"] = shape.tolist()
    predictor.manual_initialization(trainer.network, trainer.plans_manager, trainer.configuration_manager,
                                    None, trainer.dataset_json, type(trainer).__name__, None)
    if dataset is None:
        dataset = trainer.dataset_class(trainer.preprocessed_dataset_folder, val)
    metrics = []
    for key in val:
        image, mask, *_ = dataset.load_case(key)
        volume = torch.from_numpy(np.array(image[:])).float()
        if post_only:
            volume[0].zero_()
        original = volume.shape[1:]
        if plane_size and original[:2] != (plane_size, plane_size):
            volume = torch.nn.functional.interpolate(
                volume[None], (plane_size, plane_size, original[-1]), mode="area")[0]
        logits = predictor.predict_sliding_window_return_logits(volume)
        if logits.shape[1:] != original:
            logits = torch.nn.functional.interpolate(
                logits[None].float(), original, mode="trilinear", align_corners=False)[0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite predictions")
        pred = logits.argmax(0).cpu().numpy() == 1
        ref = np.array(mask[0]) == 1
        if on_case is not None:
            on_case(len(metrics), logits.float().softmax(0)[1].cpu().numpy(), ref)
        dice = 2*np.logical_and(pred, ref).sum() / (pred.sum() + ref.sum())
        tp = np.logical_and(pred, ref).sum()
        metrics.append({"dice": float(dice), "predicted_voxels": int(pred.sum()), "reference_voxels": int(ref.sum()),
                        "precision": float(tp/max(1, pred.sum())), "recall": float(tp/ref.sum())})
    return metrics


def patch(image, mask, shape, center):
    start = np.maximum(0, np.minimum(center-shape//2, np.array(mask.shape[1:])-shape))
    slices = (slice(None),) + tuple(slice(a, a+b) for a,b in zip(start, shape))
    y = mask[slices]
    pad = [(0, 0)] + [(0, int(a-b)) for a,b in zip(shape, y.shape[1:])]
    return np.pad(np.array(image[slices]), pad), np.pad(y == 1, pad)


@torch.no_grad()
def choose_background(trainer, images, targets):
    """Score only the eight known-negative patches per training case."""
    negatives = images[1::2]
    if targets[1::2].any() or len(negatives) % 8:
        raise ValueError("Invalid training background pool")
    trainer.network.eval()
    scores = []
    try:
        with torch.autocast("cuda"):
            for group in negatives.split(2):
                logits = trainer.network(group.to(trainer.device))[0]
                probability = logits.float().softmax(1)[:, 1].flatten(1)
                scores.append(probability.topk(256, dim=1).values.mean(1).cpu())
    finally:
        trainer.network.train()
    return torch.cat(scores).view(-1, 8).topk(4, dim=1).indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("ispy", "mama"), default="ispy")
    parser.add_argument("--mixed", action="store_true", help="100 updates with background and jitter")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--post-only", action="store_true")
    parser.add_argument("--hard-negatives", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    mixed = args.mixed
    if args.hard_negatives and (not mixed or args.post_only):
        parser.error("--hard-negatives needs --mixed and both phases")
    steps = args.steps if args.steps is not None else (100 if mixed else 20)
    if steps < 4:
        parser.error("Use at least four updates")
    rng = np.random.default_rng(args.seed)
    augmentation = np.random.default_rng(args.seed + 1)
    trial = DATA / "runs" / (args.cohort + "_technical")
    number = 903 if args.cohort == "mama" else 902
    dataset_name = f"Dataset{number}_BreastDCE"
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[key] = str(trial / key)
        (trial / key).mkdir(parents=True, exist_ok=True)
    os.environ["nnUNet_compile"] = "false"
    setup(args.cohort, trial, dataset_name, number)
    from nnunetv2.run.run_training import get_trainer_from_args
    torch.manual_seed(args.seed)
    trainer = get_trainer_from_args(dataset_name, "3d_fullres", 0, plans_identifier="nnUNetResEncUNetMPlans")
    trainer.initialize()
    train, val = trainer.do_split()
    if set(train) & set(val) or len(train) != 8 or len(val) != 2:
        raise ValueError("Unexpected fold")
    dataset = trainer.dataset_class(trainer.preprocessed_dataset_folder, train)
    strides = np.prod(trainer.configuration_manager.pool_op_kernel_sizes, axis=0)
    shape = np.maximum(2*strides, (48//strides)*strides).astype(int)
    images, targets = [], []
    for key in train:
        image, mask, *_ = dataset.load_case(key)
        mask = np.array(mask[:1])
        center = np.argwhere(mask[0] == 1).mean(0).astype(int)
        if mixed:
            image = np.array(image[:])
            points = np.argwhere(mask[0] == 1)
            for _ in range(8):
                positive = points[rng.integers(len(points))] + rng.integers(-shape//4, shape//4)
                for _ in range(100):
                    background = rng.integers(np.array(mask.shape[1:]))
                    bx, by = patch(image, mask, shape, background)
                    if not by.any():
                        break
                else:
                    raise ValueError("No background patch")
                px, py = patch(image, mask, shape, positive)
                images.extend([px, bx])
                targets.extend([py, by])
        else:
            px, py = patch(image, mask, shape, center)
            images.append(px)
            targets.append(py)
    x, y = torch.tensor(np.stack(images)).float(), torch.tensor(np.stack(targets)).float()
    if not torch.isfinite(x).all() or not all(v.any() for v in (y[::2] if mixed else y)):
        raise ValueError("Invalid training patches")
    before = next(trainer.network.parameters()).detach().clone()
    losses = []
    hard = None
    for step in range(steps):
        if args.hard_negatives and step == steps//2:
            hard = choose_background(trainer, x, y)
        if mixed and step % (len(x)//2) == 0:
            order = rng.permutation(len(x)//2)
        i = 2*(int(order[step % len(order)]) if mixed else step % 4)
        scales = trainer._get_deep_supervision_scales()
        inputs, truth = x[i:i+2].clone(), y[i:i+2]
        if hard is not None:
            patient = i//16
            negative = int(hard[patient, (i//2) % 4])
            inputs[1] = x[patient*16 + 2*negative + 1]
        if args.augment:
            axes = [j for j in (2, 3, 4) if augmentation.random() < .5]
            inputs, truth = inputs.flip(axes), truth.flip(axes)
            inputs = inputs * float(augmentation.uniform(.9, 1.1)) + .025*torch.randn_like(inputs)
        if args.post_only:
            inputs[:, 0].zero_()
        labels = [torch.nn.functional.interpolate(truth, scale_factor=tuple(s)).long() for s in scales]
        loss = trainer.train_step({"data": inputs, "target": labels})["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite segmentation loss")
        losses.append(loss.item())
    if torch.equal(before, next(trainer.network.parameters())):
        raise ValueError("No parameter update")
    heldout = evaluate(trainer, val, shape, args.post_only)
    result = {"scope": "whole preprocessed validation volumes, no reuse", "mixed": mixed,
              "validation": heldout, "seed": args.seed, "steps": steps,
              "augment": args.augment, "post_only": args.post_only, "hard_negatives": args.hard_negatives,
              "shape": shape.tolist(), "train": len(train), "reserved": len(val),
              "losses": losses, "first_four": float(np.mean(losses[:4])),
              "last_four": float(np.mean(losses[-4:])), "peak_mib": torch.cuda.max_memory_allocated()/2**20}
    name = "mixed" if mixed else "metrics"
    if args.seed != 42 or args.augment or args.post_only or args.steps or args.hard_negatives:
        name += f"_{steps}_{args.seed}_aug{int(args.augment)}_post{int(args.post_only)}"
    if args.hard_negatives:
        name += "_hard"
    save_json(trial / (name+".json"), result)
    print({k:v for k,v in result.items() if k != "losses"})


if __name__ == "__main__":
    main()
