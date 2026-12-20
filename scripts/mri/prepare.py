"""Prepare a private nnU-Net dataset from a reviewed index MRI manifest."""
import argparse
import csv
import json
import os
from pathlib import Path
import re

import numpy as np
import SimpleITK as sitk

from scripts.mri.mri_io import affine, binary, digest, preview, read_volume, same_grid
from scripts.project_data import DATA, save_json

FIELDS = ["patient_key", "study_uid", "source_id", "pre", "post1", "mask"]
RAW = DATA / "raw"


def records(manifest, crosswalk, split):
    spec = json.loads(split.read_text())
    if spec["sha256"] != digest(crosswalk):
        raise ValueError("Crosswalk changed since split")
    roles = {}
    for role, keys in spec["patients"].items():
        for key in keys:
            if key in roles:
                raise ValueError("Overlapping splits")
            roles[key] = role
    with crosswalk.open(encoding="utf-8-sig", newline="") as stream:
        verified = {(r["patient_key"], r["study_uid"], r["source_id"]): r["collection"]
                    for r in csv.DictReader(stream)}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Expected CSV header {FIELDS}")
        rows = list(reader)
    used, paths = set(), set()
    for r in rows:
        key = r["patient_key"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", key) or key in used:
            raise ValueError("Invalid or duplicate patient key")
        used.add(key)
        if (key, r["study_uid"], r["source_id"]) not in verified:
            raise ValueError(f"Unverified index study for {key}")
        r["role"] = roles[key]
        r["collection"] = verified[key, r["study_uid"], r["source_id"]]
        for field in ("pre", "post1", "mask"):
            if field == "mask" and not r[field]:
                continue
            path = (RAW / r[field]).resolve()
            if not r[field] or not path.is_relative_to(RAW.resolve()) or path in paths:
                raise ValueError(f"Invalid or reused {field} path for {key}")
            paths.add(path)
    return rows


def convert(row, directory, training):
    key = row["patient_key"]
    image_dir = directory / ("imagesTr" if training else "images")
    labels = directory / ("labelsTr" if training else "references")
    for folder in (image_dir, labels, directory / "qc"):
        folder.mkdir(parents=True, exist_ok=True)
    pre, a = read_volume(RAW / row["pre"])
    post, b = read_volume(RAW / row["post1"])
    if (a is None) != (b is None) or (a and (a[0] != row["study_uid"] or
            a[0] != b[0] or a[1] == b[1] or a[2] != b[2])):
        raise ValueError("DICOM phases must be different series of one verified study")
    same_grid(pre, post)
    if np.array_equal(sitk.GetArrayViewFromImage(pre), sitk.GetArrayViewFromImage(post)):
        raise ValueError("Identical contrast phases")
    info = {"original_size": pre.GetSize(), "original_affine_zyx_lps": affine(pre).tolist(),
            "series_uids": [a[1], b[1]] if a else None, "sha256": {}}
    mask = None
    if row["mask"]:
        label, _ = read_volume(RAW / row["mask"])
        same_grid(pre, label)
        label = sitk.DICOMOrient(label, "LPS")
        mask = binary(label)
        if not mask.any():
            raise ValueError("Empty reference mask")
        target = labels / f"{key}.nii.gz"
        sitk.WriteImage(sitk.Cast(label, sitk.sitkUInt8), str(target))
        info["sha256"]["mask"] = digest(target)
    elif training:
        raise ValueError("Training/validation mask required")
    for i, image in enumerate((pre, post)):
        image = sitk.DICOMOrient(sitk.Cast(image, sitk.sitkFloat32), "LPS")
        if i == 0:
            reference = image
        else:
            same_grid(reference, image)
            if mask is not None:
                same_grid(image, label)
            preview(image, mask, directory / "qc" / f"{key}.png")
        path = image_dir / f"{key}_{i:04d}.nii.gz"
        sitk.WriteImage(image, str(path))
        info["sha256"][str(i)] = digest(path)
    return info


def prepare(rows, directory, mode, hashes):
    training = mode == "development"
    groups = ("train", "val") if training else (mode,)
    selected = [r for r in rows if r["role"] in groups]
    split = {g: sorted(r["patient_key"] for r in selected if r["role"] == g) for g in groups}
    if not all(split.values()):
        raise ValueError(f"Missing cases for {groups}")
    directory.mkdir(parents=True, exist_ok=False)
    index = []
    for r in selected:
        try:
            details = convert(r, directory, training)
        except Exception as exc:
            save_json(directory / "failure.json", {"patient_key": r["patient_key"], "error": str(exc)})
            raise
        index.append({**r, **details})
        print(f"Prepared {len(index)}/{len(selected)}", flush=True)
    if training:
        save_json(directory / "dataset.json", {"channel_names": {"0": "pre", "1": "post1"},
                  "labels": {"background": 0, "tumor": 1}, "numTraining": len(index),
                  "file_ending": ".nii.gz"})
        save_json(directory / "splits_final.json", [split])
    save_json(directory / "index.json", {"mode": mode, "sources": hashes, "cases": index})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--crosswalk", type=Path, default=DATA / "manifests/patient_crosswalk.csv")
    parser.add_argument("--split", type=Path, default=DATA / "splits/segmentation.json")
    parser.add_argument("--mode", choices=["development", "internal_test", "duke"], default="development")
    parser.add_argument("--id", type=int, default=501, choices=range(1, 1000), metavar="N")
    args = parser.parse_args()
    if json.loads(args.split.read_text(encoding="utf-8")).get("pilot_sha256") != digest(
            DATA/"manifests/pilot_ids.json"):
        raise ValueError("Missing or outdated pilot exclusions")
    rows = records(args.manifest, args.crosswalk, args.split)
    name = f"Dataset{args.id:03d}_BreastDCE"
    dest = (Path(os.environ["nnUNet_raw"]) / name if args.mode == "development"
            else DATA / "derived" / name / args.mode)
    hashes = {k: digest(getattr(args, k)) for k in ("manifest", "crosswalk", "split")}
    prepare(rows, dest, args.mode, hashes)


if __name__ == "__main__":
    main()
