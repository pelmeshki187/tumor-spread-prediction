"""Patient bootstrap. One row per patient."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.project_data import save_json


def summary(rows):
    result = dict(n=len(rows), failed=sum("error" in r for r in rows))
    for field in ("dice", "recall", "precision", "missed", "focus_recall",
                  "signed_relative_error", "signed_volume_error_ml", "volume_error_ml", "hd95_mm",
                  "empty_prediction", "false_foci", "false_foci_ml", "diameter_error_mm",
                  "relative_volume_error"):
        values = [r[field] for r in rows if r.get(field) is not None]
        if values:
            rng = np.random.default_rng(42)
            boot = rng.choice(values, (2000, len(values))).mean(axis=1)
            result[field] = dict(n=len(values), mean=float(np.mean(values)),
                                 ci95=np.quantile(boot, [.025, .975]).tolist() if len(values)>1 else None)
            if field == "missed":
                # Wilson stays informative even when there are no observed misses.
                n, p, z = len(values), result[field]["mean"], 1.96
                center = p + z*z/(2*n)
                radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
                result[field]["ci95"] = np.clip(
                    np.array([center-radius, center+radius])/(1+z*z/n), 0, 1).tolist()
    return result


def aggregate(rows, size):
    groups = {}
    for r in rows:
        role = r["role"]
        tags = ["all", "source/"+r["collection"]]
        if r.get(size) is not None:
            tags.append("size/"+r[size])
        for tag in tags:
            groups.setdefault(role+"/"+tag, []).append(r)
    return {k: summary(v) for k, v in sorted(groups.items())}


def report(path):
    rows = []
    for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        row = {**case, **case.get("metrics", {})}
        if "reference" in row:
            v = row["reference"]["volume_ml"]
            row["size"] = "<1ml" if v < 1 else "1-10ml" if v < 10 else ">=10ml"
        rows.append(row)
    save_json(path.with_name("quality.json"), aggregate(rows, "size"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rois", type=Path, required=True)
    args = parser.parse_args()
    report(args.rois)
