"""Evaluate predicted masks and cache two-channel physical crops for SSL."""
import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from scripts.mri.mask_metrics import compare_masks
from scripts.mri.mri_io import affine, binary, digest, preview, read_volume, same_grid
from scripts.project_data import save_json


def crop(images, label, size, margin, *, offset_mm=None, return_grid=False):
    mask = binary(label)
    points = np.argwhere(mask)[:, ::-1]
    if not len(points):
        raise ValueError("empty_prediction")
    lo, hi = points.min(axis=0), points.max(axis=0)
    extent = (hi-lo+1)*label.GetSpacing()
    step = float((extent.max()+2*margin)/size)
    center = label.TransformContinuousIndexToPhysicalPoint(((lo+hi)/2).tolist())
    basis = np.array(label.GetDirection()).reshape(3, 3)
    origin = np.asarray(center) - basis @ np.full(3, step*(size-1)/2)
    if offset_mm is not None:
        origin += basis @ np.asarray(offset_mm)
    channels = []
    for image in images:
        same_grid(label, image)
        roi = sitk.Resample(image, [size]*3, sitk.Transform(), sitk.sitkLinear,
                            origin.tolist(), [step]*3, label.GetDirection(), 0., sitk.sitkFloat32)
        channels.append(sitk.GetArrayFromImage(roi))
    x = np.stack(channels)
    # Shared scaling preserves relative contrast between phases.
    if not np.isfinite(x).all() or x.std() < 1e-6:
        raise ValueError("invalid_crop")
    result = ((x-x.mean())/x.std()).astype(np.float32), step
    return (*result, roi) if return_grid else result


def prepare(dataset, predictions, dest, size, margin, checkpoint, *, validation_only=False):
    if size < 16 or margin <= 0 or not np.isfinite(margin):
        raise ValueError("Invalid crop settings")
    index = json.loads((dataset / "index.json").read_text())
    development = index["mode"] == "development"
    if validation_only and not development:
        raise ValueError("Validation requires development data")
    image_dir = dataset / ("imagesTr" if development else "images")
    labels = dataset / ("labelsTr" if development else "references")
    spec = {"size": size, "margin_mm": margin, "segmenter_sha256": digest(checkpoint)}
    provenance = json.loads((predictions/"prediction.json").read_text())
    if (provenance["segmenter_sha256"] != spec["segmenter_sha256"]
            or provenance["index_sha256"] != digest(dataset/"index.json")):
        raise ValueError("Prediction weights or index mismatch")
    result = {"spec": spec, "sources": index["sources"], "mode": index["mode"],
              "index_sha256": digest(dataset / "index.json"), "cases": []}
    dest.mkdir(parents=True, exist_ok=False)
    for row in index["cases"]:
        if validation_only and row["role"] != "val":
            continue
        key = row["patient_key"]
        status = {k: row[k] for k in ("patient_key", "role", "source_id", "study_uid")}
        status["collection"] = row.get("collection", "unknown")
        result["cases"].append(status)
        path = predictions / f"{key}.nii.gz"
        if not path.exists():
            status["error"] = "missing_prediction"
            continue
        if provenance["masks"].get(path.name) != digest(path):
            raise ValueError("Changed prediction mask")
        try:
            label, _ = read_volume(path)
            mask = binary(label)
            status["mask_sha256"] = digest(path)
            images = []
            for i in range(2):
                source = image_dir / f"{key}_{i:04d}.nii.gz"
                if digest(source) != row["sha256"][str(i)]:
                    raise ValueError("Changed input volume")
                image, _ = read_volume(source)
                same_grid(image, label)
                images.append(image)
            preview(images[1], mask, dest / f"{key}.png")
            if row["mask"]:
                source = labels / f"{key}.nii.gz"
                if digest(source) != row["sha256"]["mask"]:
                    raise ValueError("Changed reference")
                truth, _ = read_volume(source)
                status["metrics"] = compare_masks(binary(truth), mask, affine(truth), affine(label))
            status["volume_mm3"] = float(mask.sum()*abs(np.linalg.det(affine(label)[:3, :3])))
            x, status["spacing_mm"] = crop(images, label, size, margin)
            target = dest / f"{key}.npy"
            np.save(target, x, allow_pickle=False)
            status["sha256"] = digest(target)
        except (ValueError, RuntimeError) as exc:
            status["error"] = str(exc)
    result["failed"] = sum("error" in r for r in result["cases"])
    save_json(dest / "rois.json", result)
    print(f"Cases {len(result['cases'])}, failed {result['failed']}")
    if result["failed"] == len(result["cases"]):
        raise RuntimeError("No usable predictions, see rois.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "predictions", "dest", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--margin", type=float, default=12.)
    args = parser.parse_args()
    prepare(**vars(args))
