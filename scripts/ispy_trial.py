"""Isolated engineering trial on 10 BreastDCEDL I-SPY 1 volumes. No reusable weights."""
import json
import os
import argparse

import numpy as np
import torch

from mri_io import digest
from nnunet_stage import stage
from prepare_mri import prepare
from project_data import DATA, save_json

TRIAL = DATA / "runs/ispy_technical"
NAME = "Dataset902_BreastDCE"


def setup():
    source = DATA / "raw/breastdcedl_ispy_sample/source.json"
    cases = json.loads(source.read_text())["cases"]
    if len(set(cases)) != 10 or len(cases) != 10:
        raise ValueError("Expected 10 separate patients")
    rows = []
    for i, key in enumerate(cases):
        prefix = f"breastdcedl_ispy_sample/{key}_"
        rows.append({"patient_key": key, "study_uid": "index", "source_id": key,
                     "pre": prefix+"acq0.nii.gz", "post1": prefix+"acq1.nii.gz",
                     "mask": prefix+"mask.nii.gz", "role": "train" if i < 8 else "val"})
    raw = TRIAL / "nnUNet_raw" / NAME
    if not raw.exists():
        prepare(rows, raw, "development", {"split": "technical_only", "source": digest(source)})
    if not (TRIAL / "nnUNet_preprocessed" / NAME / "verified_inputs.json").exists():
        stage("plan", 902, processes=1)


@torch.inference_mode()
def evaluate(trainer, val, shape):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    trainer.set_deep_supervision_enabled(False)
    trainer.network.eval()
    predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=False,
                                perform_everything_on_device=True, allow_tqdm=False)
    trainer.configuration_manager.configuration["patch_size"] = shape.tolist()
    predictor.manual_initialization(trainer.network, trainer.plans_manager, trainer.configuration_manager,
                                    None, trainer.dataset_json, type(trainer).__name__, None)
    dataset = trainer.dataset_class(trainer.preprocessed_dataset_folder, val)
    metrics = []
    for key in val:
        image, mask, *_ = dataset.load_case(key)
        volume = torch.from_numpy(np.array(image[:])).float()
        logits = predictor.predict_sliding_window_return_logits(volume)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite predictions")
        pred = logits.argmax(0).cpu().numpy() == 1
        ref = np.array(mask[0]) == 1
        dice = 2*np.logical_and(pred, ref).sum() / (pred.sum() + ref.sum())
        metrics.append({"dice": float(dice), "predicted_voxels": int(pred.sum()), "reference_voxels": int(ref.sum())})
    return metrics


def patch(image, mask, shape, center):
    start = np.maximum(0, np.minimum(center-shape//2, np.array(mask.shape[1:])-shape))
    slices = (slice(None),) + tuple(slice(a, a+b) for a,b in zip(start, shape))
    y = mask[slices]
    pad = [(0, 0)] + [(0, int(a-b)) for a,b in zip(shape, y.shape[1:])]
    return np.pad(np.array(image[slices]), pad), np.pad(y == 1, pad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="100 updates with background and jitter")
    mixed = parser.parse_args().mixed
    rng = np.random.default_rng(42)
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[key] = str(TRIAL / key)
        (TRIAL / key).mkdir(parents=True, exist_ok=True)
    os.environ["nnUNet_compile"] = "false"
    setup()
    from nnunetv2.run.run_training import get_trainer_from_args
    torch.manual_seed(42)
    trainer = get_trainer_from_args(NAME, "3d_fullres", 0, plans_identifier="nnUNetResEncUNetMPlans")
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
    for step in range(100 if mixed else 20):
        if mixed and step % (len(x)//2) == 0:
            order = rng.permutation(len(x)//2)
        i = 2*(int(order[step % len(order)]) if mixed else step % 4)
        scales = trainer._get_deep_supervision_scales()
        labels = [torch.nn.functional.interpolate(y[i:i+2], scale_factor=tuple(s)).long() for s in scales]
        loss = trainer.train_step({"data": x[i:i+2], "target": labels})["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite segmentation loss")
        losses.append(loss.item())
    if torch.equal(before, next(trainer.network.parameters())):
        raise ValueError("No parameter update")
    heldout = evaluate(trainer, val, shape)
    result = {"scope": "whole preprocessed validation volumes, no reuse", "mixed": mixed,
              "validation": heldout,
              "shape": shape.tolist(), "train": len(train), "reserved": len(val),
              "losses": losses, "first_four": float(np.mean(losses[:4])),
              "last_four": float(np.mean(losses[-4:])), "peak_mib": torch.cuda.max_memory_allocated()/2**20}
    save_json(TRIAL / ("mixed.json" if mixed else "metrics.json"), result)
    print({k:v for k,v in result.items() if k != "losses"})


if __name__ == "__main__":
    main()
