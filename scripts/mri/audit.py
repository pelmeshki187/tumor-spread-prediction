"""Audit one combined private MRI manifest before selecting a training subset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from scripts.mri.mri_io import read_volume, binary, digest, same_grid
from scripts.mri.prepare import RAW, records
from scripts.project_data import DATA, save_json
from scripts.mri.split import assign


def fingerprint(image):
    canonical = sitk.DICOMOrient(sitk.Cast(image, sitk.sitkFloat32), "LPS")
    pixels = sitk.GetArrayViewFromImage(canonical)
    h = hashlib.sha256(str(pixels.shape).encode())
    h.update(pixels)
    return h.hexdigest()


def audit(manifest, walk, split, pilots, dest):
    spec = json.loads(split.read_text(encoding="utf-8"))
    ids = json.loads(pilots.read_text(encoding="utf-8"))
    if (spec.get("pilot_sha256") != digest(pilots) or len(set(ids)) < 170
            or spec["patients"] != assign(pd.read_csv(walk, dtype=str), set(ids))):
        raise ValueError("Recreate the reviewed split with full pilot exclusions")
    rows = records(manifest, walk, split)
    seen, duplicates, counts = {}, [], Counter()
    for r in rows:
        key = r["patient_key"]
        for phase in ("pre", "post1"):
            image, _ = read_volume(RAW/r[phase])
            code = fingerprint(image)
            if code in seen:
                duplicates.append([seen[code], [key, phase]])
            seen[code] = [key, phase]
        size = "unknown"
        if r["mask"] and r["role"] in ("train", "val", "internal_test"):
            label, _ = read_volume(RAW/r["mask"])
            same_grid(image, label)
            ml = binary(label).sum()*np.prod(label.GetSpacing())/1000
            size = "empty" if not ml else "<1" if ml < 1 else "1-10" if ml < 10 else ">=10"
        counts[r["role"], r["collection"], size] += 1
    present = {r["patient_key"] for r in rows}
    missing = {role: sorted(set(keys)-present) for role, keys in spec["patients"].items()}
    report = dict(split=digest(split), manifest=digest(manifest), crosswalk=digest(walk),
                  pilots=digest(pilots), duplicate_phases=duplicates, missing=missing,
                  counts=[dict(role=a, collection=b, ml=c, n=n) for (a,b,c),n in sorted(counts.items())],
                  fingerprints=seen)
    save_json(dest, report)
    if duplicates:
        raise ValueError("Duplicate voxel data. Review the private audit before training.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--crosswalk", dest="walk", type=Path, default=DATA/"manifests/patient_crosswalk.csv")
    parser.add_argument("--split", type=Path, default=DATA/"splits/segmentation.json")
    parser.add_argument("--pilots", type=Path, default=DATA/"manifests/pilot_ids.json")
    parser.add_argument("--dest", type=Path, default=DATA/"manifests/audit.json")
    audit(**vars(parser.parse_args()))
