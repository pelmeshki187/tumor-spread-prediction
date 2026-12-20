"""Audit Duke feature timing on frozen OOF membership. Print aggregates only."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from openpyxl import load_workbook


MRI = "Days to MRI (From the Date of Diagnosis)"
SURGERY = "Days to Surgery (from the date of diagnosis)"
FIELDS = {
    "Nodes": ("Lymphadenopathy or Suspicious Nodes", (0, 1)),
    "stage_N": ("Staging(Nodes)#(Nx replaced by -1)[N]", (0, 1, 2, 3)),
    "ER": ("ER", (0, 1)),
    "PR": ("PR", (0, 1)),
    "HER2": ("HER2", (0, 1)),
    "grade": ("Nottingham grade", (1, 2, 3)),
}


def audit(rows, ids):
    selected = set(ids)
    if not ids or len(selected) != len(ids) or not all(ids):
        raise ValueError("Missing or duplicate OOF IDs")
    seen = set()
    timing = Counter()
    coverage = {key: Counter() for key in FIELDS}
    for row in rows:
        pid = row["Patient ID"]
        if pid not in selected:
            continue
        if pid in seen:
            raise ValueError("Duplicate clinical ID")
        seen.add(pid)
        day = row[MRI]
        if type(day) not in (int, float):
            raise ValueError("Missing MRI day")
        group = "before" if day < 0 else "same" if day == 0 else "after"
        timing[group] += 1
        surgery = row[SURGERY]
        if type(surgery) not in (float, int):
            timing["surgery_unknown"] += 1
        elif surgery <= day:
            timing["surgery_by_mri_day"] += 1
        for key, (label, codes) in FIELDS.items():
            if row[label] in codes:
                coverage[key][group] += 1
                coverage[key]["total"] += 1
    if seen != selected:
        raise ValueError("OOF IDs missing from clinical table")
    return dict(n=len(seen), mri_vs_diagnosis=timing, valid_codes=coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clinical", type=Path)
    parser.add_argument("oof", type=Path)
    args = parser.parse_args()
    with args.oof.open(encoding="utf-8-sig", newline="") as stream:
        ids = [row["patient_id"] for row in csv.DictReader(stream)]
    book = load_workbook(args.clinical, read_only=True, data_only=True)
    try:
        rows = book["Data"].values
        next(rows)
        header = [str(x).strip() for x in next(rows)]
        next(rows)
        for label in ["Patient ID", MRI, SURGERY, *(x[0] for x in FIELDS.values())]:
            if header.count(label) != 1:
                raise ValueError(f"Missing or ambiguous column: {label}")
        print(json.dumps(audit((dict(zip(header, row)) for row in rows), ids), indent=2))
    finally:
        book.close()


if __name__ == "__main__":
    main()
