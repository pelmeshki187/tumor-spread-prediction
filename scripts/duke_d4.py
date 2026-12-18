"""Export reviewed, unnormalized Duke MRI shape and enhancement features."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label

from mask_metrics import geometry
from project_data import save_json, sha256

FEATURES = ["diameter_mm", "sphericity", "enhancement"]
FIELDS = ["patient_id", "study_uid", "mask_sha256", "volume_mm3", *FEATURES, "error"]


def measure(mask, grid, pre, post, noise_floor):
    from skimage.measure import marching_cubes, mesh_surface_area

    if not np.isfinite(noise_floor) or noise_floor <= 0:
        raise ValueError("invalid_noise_floor")
    if pre.shape != mask.shape or post.shape != mask.shape or not mask.any():
        raise ValueError("empty_or_mismatched_mask")
    info, _ = geometry(mask, grid)
    mask = mask.astype(bool)
    baseline = float(np.median(pre[mask]))
    enhanced = float(np.median(post[mask]))
    if not np.isfinite([baseline, enhanced]).all() or baseline <= noise_floor:
        raise ValueError("insufficient_signal")
    components, _ = label(mask)
    largest = int(np.argmax(np.bincount(components.ravel())[1:])) + 1
    focus = components[find_objects(components)[largest-1]] == largest
    spacing = np.linalg.norm(grid[:3, :3], axis=0)
    vertices, faces, _, _ = marching_cubes(np.pad(focus, 1).astype(float), .5, spacing=spacing)
    area = mesh_surface_area(vertices, faces)
    volume = focus.sum() * spacing.prod()
    return dict(volume_mm3=info["volume_ml"] * 1000, diameter_mm=info["diameter_mm"],
                sphericity=np.cbrt(np.pi * (6 * volume)**2) / area,
                enhancement=(enhanced - baseline) / baseline)


def export(dataset, predictions, rois, review, output, noise_floor):
    import SimpleITK as sitk
    from mri_io import affine, binary, read_volume, same_grid

    index = json.loads((dataset / "index.json").read_text())
    manifest = json.loads(rois.read_text())
    if (index["mode"] != "duke" or manifest["mode"] != "duke" or
            manifest["index_sha256"] != sha256(dataset / "index.json")):
        raise ValueError("Expected matched Duke ROI and input manifests")
    if not np.isfinite(noise_floor) or noise_floor <= 0:
        raise ValueError("Expected positive training-derived noise floor")
    with review.open(encoding="utf-8-sig", newline="") as stream:
        decisions = list(csv.DictReader(stream))
    approved = {(r["patient_id"], r["study_uid"], r["mask_sha256"]) for r in decisions
                if r["aligned"] == "1" and r["same_scale"] == "1"}
    if len(set(r["patient_id"] for r in decisions)) != len(decisions):
        raise ValueError("Duplicate QC decisions")
    sources = {r["patient_key"]: r for r in index["cases"]}
    rows = []
    for case in manifest["cases"]:
        key = case["patient_key"]
        source = sources[key]
        if any(source[k] != case[k] for k in ("study_uid", "source_id")):
            raise ValueError("Wrong study or patient")
        identity = case["source_id"], case["study_uid"], case.get("mask_sha256", "")
        row = dict(zip(FIELDS[:3], identity))
        rows.append(row)
        if case.get("error") or identity not in approved:
            row["error"] = case.get("error") or "phase_qc_unconfirmed"
            continue
        path = predictions / f"{key}.nii.gz"
        if sha256(path) != identity[2]:
            raise ValueError("Changed segmentation")
        ref, _ = read_volume(path)
        phases = []
        for i in range(2):
            path = dataset / "images" / f"{key}_{i:04d}.nii.gz"
            if sha256(path) != source["sha256"][str(i)]:
                raise ValueError("Changed phase")
            image, _ = read_volume(path)
            same_grid(ref, image)
            phases.append(sitk.GetArrayFromImage(image))
        try:
            row.update(measure(binary(ref), affine(ref), *phases, noise_floor))
        except ValueError as exc:
            row["error"] = str(exc)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    save_json(output.with_suffix(".provenance.json"), dict(input_sha256=sha256(rois),
              csv_sha256=sha256(output), review_sha256=sha256(review), noise_floor=noise_floor,
              code_sha256=sha256(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "predictions", "rois", "review", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--noise-floor", type=float, required=True)
    export(**vars(parser.parse_args()))
