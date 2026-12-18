"""Field-of-view experiment restricted to the two visually checked local grids."""
import json

import blosc2
import numpy as np

from analyze_dynamic import aggregate, measure
from project_data import DATA, save_json


def anterior_first(arr, cohort):
    if cohort == "ispy":
        return arr
    if cohort == "mama":
        return np.moveaxis(arr, 2, 0)[::-1]
    raise ValueError("Unknown orientation")


def depth(mask):
    positions = np.flatnonzero(mask.any(axis=(1, 2)))
    if not len(positions):
        raise ValueError("Empty training mask")
    return (int(positions[-1]) + 1) / mask.shape[0]


def fit(cohort):
    trial = DATA / "runs" / (cohort + "_technical")
    folder, = (trial / "nnUNet_preprocessed").glob("Dataset*_BreastDCE")
    split = json.loads((folder / "splits_final.json").read_text())[0]
    if set(split["train"]) & set(split["val"]) or len(set(split["train"])) != 8:
        raise ValueError("Unexpected split")
    limits = []
    for key in split["train"]:
        path = folder / "nnUNetPlans_3d_fullres" / (key + "_seg.b2nd")
        mask = blosc2.open(str(path), mode="r")
        limits.append(depth(anterior_first(mask[0] == 1, cohort)))
    # Leave-one-out diagnostic: does the margin cover unseen training labels?
    missed = sum(d > max(limits[:i] + limits[i+1:]) + .05 for i, d in enumerate(limits))
    return min(1., max(limits) + .05), missed


def restrict(prob, ref, limit, cohort, spacing):
    pred = prob > .5
    view = anterior_first(pred, cohort)
    cut = int(np.ceil(limit * len(view)))
    view[cut:] = False
    retained = float(anterior_first(ref, cohort)[:cut].sum()/ref.sum())
    return dict(**measure(pred, ref, spacing), retained=retained)


if __name__ == "__main__":
    for cohort in ("ispy", "mama"):
        trial = DATA / "runs" / (cohort + "_technical")
        plan, = (trial / "nnUNet_preprocessed").glob("*/nnUNetResEncUNetMPlans.json")
        spacing = np.array(json.loads(plan.read_text())["configurations"]["3d_fullres"]["spacing"])
        limit, missed = fit(cohort)
        rows = []
        for i in range(2):
            with np.load(trial / f"dynamic64/1000_{i}.npz") as data:
                rows.append(restrict(data["prob"], data["ref"], limit, cohort, spacing))
        print(cohort, limit, missed, aggregate(rows))
        save_json(trial / "v3/depth1000.json", dict(limit=limit, missed=missed,
                                                    mean=aggregate(rows), cases=rows))
