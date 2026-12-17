"""Assign verified crosswalk records by patient, holding out all Duke identities."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_duke_baseline import SEED, sha256
from project_data import DATA, save_json


def assign(records):
    columns = ["collection", "source_id", "patient_key", "study_uid", "evidence", "role"]
    if list(records) != columns or records.empty:
        raise ValueError(f"Expected {columns}")
    if records.isna().any().any() or any((records[c].str.strip() == "").any() for c in columns):
        raise ValueError("Incomplete crosswalk")
    records = records.apply(lambda col: col.str.strip())
    if not records.role.isin(["development", "duke", "external", "unresolved"]).all():
        raise ValueError("Unknown role")
    if records.duplicated(["collection", "source_id", "study_uid"]).any():
        raise ValueError("Duplicate study record")
    for keys in (["collection", "source_id"], ["study_uid"]):
        if records.groupby(keys).patient_key.nunique().max() > 1:
            raise ValueError("Conflicting patient mapping")
    duke = records.collection.str.contains("duke", case=False) | records.source_id.str.match(
        r"(?i)^(duke|breast_mri)")
    roles = records.role.copy()
    roles[duke & roles.eq("development")] = "duke"
    result = {k: [] for k in ("train", "val", "internal_test", "duke", "external", "excluded")}
    groups = {}
    for patient, part in records.groupby("patient_key"):
        tags = set(roles.loc[part.index])
        if "unresolved" in tags or {"external", "duke"} <= tags:
            result["excluded"].append(patient)
        elif "external" in tags or "duke" in tags:
            result["external" if "external" in tags else "duke"].append(patient)
        else:
            groups.setdefault(tuple(sorted(part.collection.unique())), []).append(patient)
    rng = np.random.default_rng(SEED)
    for key in sorted(groups):
        patients = rng.permutation(groups[key]).tolist()
        n = len(patients)
        a, b = round(.7*n), round(.8*n)
        result["train"].extend(patients[:a])
        result["val"].extend(patients[a:b])
        result["internal_test"].extend(patients[b:])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crosswalk", type=Path)
    path = parser.parse_args().crosswalk
    split = assign(pd.read_csv(path, dtype=str))
    if not all(split[k] for k in ("train", "val", "internal_test")):
        raise ValueError("Too few verified development patients")
    save_json(DATA / "splits/segmentation.json", {"seed": SEED, "sha256": sha256(path), "patients": split})
    print({k: len(v) for k, v in split.items()})
