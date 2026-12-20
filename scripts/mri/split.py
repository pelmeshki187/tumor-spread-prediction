"""Assign verified crosswalk records by patient, holding out all Duke identities."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.project_data import DATA, SEED, save_json, sha256


def assign(records, pilot_ids=()):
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
        if (patient in pilot_ids or set(part.source_id).intersection(pilot_ids)
                or "unresolved" in tags or {"external", "duke"} <= tags):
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
    parser.add_argument("--pilot-ids", type=Path, default=DATA/"manifests/pilot_ids.json")
    args = parser.parse_args()
    path = args.crosswalk
    pilots = json.loads(args.pilot_ids.read_text(encoding="utf-8"))
    if (not isinstance(pilots, list) or not all(isinstance(s, str) and s.strip()==s and s for s in pilots)
            or len(set(pilots)) != len(pilots) or len(pilots) < 170):
        raise ValueError("Malformed list of pilot IDs")
    split = assign(pd.read_csv(path, dtype=str), set(pilots))
    if not all(split[k] for k in ("train", "val", "internal_test")):
        raise ValueError("Too few verified development patients")
    target = DATA / "splits/segmentation.json"
    spec = {"seed": SEED, "sha256": sha256(path), "pilot_sha256": sha256(args.pilot_ids),
            "patients": split}
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != spec:
        raise FileExistsError("Split changed. Archive the existing split before replacing it.")
    if not target.exists():
        save_json(target, spec)
    save_json(target.with_name("segmentation_version.json"), {"sha256": sha256(target)})
    print({k: len(v) for k, v in split.items()})
